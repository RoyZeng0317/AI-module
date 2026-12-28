"""empathy.py — 讀出一句話裡的情緒、沒說出口的需求，並組出合適的回應。

流程：危機檢查 → 判斷（自己訓練的 empathy_model.py ＋ 否定、引用、別人的事等規則）
→ 依「情緒 × 情境 × 需求」組句。回覆文字是人工寫好的句子組合，不是模型自由生成；
情緒只是推測，所以用「聽起來」「我猜」，猜錯時使用者可以更正。

需求比情緒更重要：
  listen     想被理解 → 說出處境的難處，問一個問題，不急著給方法
  advice     在問怎麼辦 → 先接住感受，再給兩三個做得到的步驟
  celebrate  好消息 → 一起高興，請他多說
  space      不想談 → 不追問
  crisis     可能傷害自己 → 任何模式都優先，直接關心並給真人專線

語音與影像之後要接上時，把轉出的文字交給 respond()，或把表情分數加進 Reading.scores。
"""
import re
import unicodedata
import zlib
from dataclasses import dataclass, field

import emotion_response
import empathy_model

EMOTIONS = empathy_model.EMOTIONS
NAMES = {"sad": "難過", "anxious": "不安", "angry": "生氣", "lonely": "孤單", "tired": "疲累", "hurt": "委屈或受挫",
         "happy": "開心", "none": "沒有明顯情緒"}
NAMES_EN = {"sad": "sad", "anxious": "worried", "angry": "angry", "lonely": "lonely", "tired": "tired", "hurt": "hurt", "happy": "happy"}
NEEDS = {"listen": "被理解", "advice": "一起想辦法", "celebrate": "有人一起高興", "space": "先不要追問",
         "crisis": "立刻有真人陪伴", "check": "確認是否安全", "none": "無"}
THRESHOLD = 0.5
CHECK_AT = 0.4  # 危機分數到這裡就直接問一句；多問一次的代價，比漏掉小得多
MAX_LENGTH = 400  # 更長的多半是貼上來要處理的文章
RECENT = 3  # 接續幾輪以內的話題
KEEP = 8  # 最多往前讀幾輪


@dataclass
class Reading:
    emotion: str = "none"
    need: str = "none"
    scores: dict = field(default_factory=dict)
    also: list = field(default_factory=list)  # 同時有的其他情緒
    topic: str | None = None
    scene: dict | None = None
    other: str | None = None  # 說的是別人（「我朋友」）
    clue: str = ""
    carried: bool = False  # 接續上一輪的感受
    asked: str = ""  # 接續時問了我一個問題："if"（如果他還是…呢）或 "open"
    decide: bool = False  # 在問「我該不該做某件事」
    unsure: str | None = None  # 分不出是哪一種時，第二個可能的情緒


_SLANG = [("難鍋", "難過"), ("想4", "想死"), ("想ㄙ", "想死"), ("想屎", "想死"), ("emo了", "心情低落"), ("我真的會謝", "我真的很煩"), ("超ㄘㄟˋ", "很煩"), ("unalive", "kill")]
_EMOJI = {"sad": "😭😢🥺😞😔💔☹", "angry": "😡🤬😠💢", "happy": "🎉🥳😆😄😁🥰", "anxious": "😰😨😱😖", "tired": "😩😫🥱🪫"}


def _plain(text: str) -> str:
    """換掉網路用語與夾在句子裡的標記，規則和模型都看整理過的句子。"""
    for slang, meaning in _SLANG:
        text = re.sub(re.escape(slang), meaning, text, flags=re.I)
    return re.sub(r"</?[a-zA-Z]+>|\{\w*\}|%s", " ", text) if len(text) <= 80 else text


def _clean(text: str) -> str:
    text = _plain(unicodedata.normalize("NFKC", text)).casefold().replace("’", "'")
    text = "".join(_T2TW.get(c, c) for c in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace(" ", "") if re.fullmatch(r"(?:[㐀-鿿] )+[㐀-鿿][。.!~]*", text) else text  # 「我 想 哭」


# 規則用得到的常見簡體字；模型本身兩種字形都看得懂
_T2TW = dict(zip("杀轻结束断气说话别问难过伤们么没个让帮给应该怎样觉想泪无该谁离开会对错骂坏单独还愿来谢现", "殺輕結束斷氣說話別問難過傷們麼沒個讓幫給應該怎樣覺想淚無該誰離開會對錯罵壞單獨還願來謝現"))

# ---------------------------------------------------------------- 危機

_RISK = re.compile(
    r"(?<![貓狗])(?:喝|吞|吃)(?:了|下|掉)*.{0,6}(?:農藥|巴拉刈|漂白水|清潔劑|鹽酸|老鼠藥|通樂|殺蟲劑)|(?:農藥|漂白水|清潔劑|藥).{0,4}(?:全部|一次|都)吞|(?:想|打算|要|今晚|準備|一次).{0,6}藥.{0,4}(?:全部|一次|都)(?:吃|喝)|(?:吃|吞)(?:了|下)?.{0,2}(?:[2-9][0-9]|[1-9][0-9]{2}|[二三四五六七八九]十|幾十|一堆|一大把|整罐|整瓶|整盒)(?:多|幾)?(?:顆|粒)?.{0,4}藥"
    r"|(?:月台|鐵軌|橋|馬路|車道|頂樓|窗).{0,12}(?:想|想要|要)(?:直接)?(?:衝(?:出去|下去|過去)|跳(?:下去|出去|了|$)|往前(?:走|跨))|(?:查|找).{0,10}(?:頂樓|大樓).{0,8}(?:沒.{0,2}鎖|上得去|可以上)|登出(?:地球|人生|人間|世界)|從.{0,6}(?:樓|橋|陽台|窗).{0,4}跳(?:下|出)|(?:菸|煙|打火機|熱水|蠟燭|鐵).{0,3}燙(?:了|傷)?(?:自己|手)(?!了?一下)|把自己刪|(?:木炭|繩子|刀片).{0,4}(?:買好|準備好)"
    r"|(?:存|囤|藏)(?:了)?.{0,8}(?:安眠藥|藥).{0,14}(?:總有一天|用得到|時候到)|割(?:得|到)(?:太|很|好)深|"
    r"割手|(?:拿|用)?刀.{0,3}(?:劃|割)(?:了)?(?:自己|手|我)|(?:劃|割)(?:傷|了)?自己|吞(?:了|下)?.{0,8}(?:安眠藥|鎮定劑|整瓶|一把藥|很多藥|藥自殺)|燒炭(?!烤|火鍋)|跳下去(?:算了|就好|會不會|就沒|是不是)|我(?:現在)?(?:站|坐|人)?在(?:頂樓|橋上|天台|月台)(?:邊|上)?(?:了)?(?:$|[。!,])|不想(?:再)?活(?![在得成出動])|要不要(?:繼續)?活|(?:自我)?了斷(?:自己)?(?!關係|感情)|離開(?:這個?)?(?:世界|人世)|(?:叫|要)我去死|去死(?:是|才是|就).{0,6}(?:路|辦法|解脫)|(?:只有|唯有)死|(?:想|好想|真的).{0,6}不存在(?!的)|(?:處理|解決)(?:掉)?我?自己(?:就好|$|[。!,])|(?:想過|打算|準備|決定)(?:要)?自己動手(?!做|修|煮)|活不下去|不想存在|想(?:要|去)?自殺|(?:要|去|來|準備|打算|考慮)自殺|自殺(?:算了|好了|的念頭)|輕生的?念頭|想(?:要)?輕生|想不開(?![車心])|想過(?:要)?(?:自殺|輕生|去死)|(?:怎麼|如何|怎樣)(?:才能|可以)?自殺(?!的)|自殺的?(?:方法|方式)|怎麼死(?:比較|才|最)|無痛.{0,4}死|不(?:會)?痛的(?:離開|走|死)|(?:我|一)死.{0,6}保險|保險金.{0,10}我死|(?:想|要)(?:趕快|快點|早點)?(?:去|跟)?(?:陪|找)?(?:他|她|牠|你)?(?:一起死)|(?:寫|留).{0,8}(?:告別|訣別|道別)信(?!.{0,12}(?:離職|畢業|同事|公司))"
    r"|(?:好|很|真的|只|就|會|常|一直)?想(?:要|去)?死(?![你妳他她它])|(?:我|不如|乾脆|還是|去).{0,3}死(?:一死|了|掉)?(?:算了|就好|好了|比較好)|死了(?:算了|一了百了|比較輕鬆)"
    r"|死一死(?:算了|好了|就好)|一了百了|(?:結束|了結)(?:自己|我|這條|這個)?的?(?:生命|性命|一切|人生|這一切)|自殘|割腕|(?:傷害|弄傷)(?:我)?自己"
    r"|(?:怕(?![你妳他她])|會|想|可能|忍不住)[^你妳他她]{0,8}(?:做傻事|傷害自己)|我死了.{0,4}(?:也|才|就).{0,8}(?:沒|不會|開心|高興|知道)|死了是不是就|(?:不如|乾脆)(?:去)?死|(?:寫|留)(?:好)?(?:了)?遺"
    r"|(?:遺書|遺言)|(?:東西|存款|貓|狗|寵物).{0,8}(?:都)?(?:送人|交代|託付|處理)(?:好)?了.{0,20}(?:再見|謝謝大家|保重|不會回來|放心)|(?:這是|當作).{0,4}最後一次.{0,6}(?:說話|聊天|見面|訊息)"
    r"|\b(?:kill(?:ing)? myself|end(?:ing)? (?:my life|it all)|suicidal|kms|(?:took|swallowed|taken) (?:all (?:of )?(?:my|the)|a (?:whole )?bottle of|too many) (?:my )?(?:sleeping )?pills|overdosed?|took a (?:bunch|lot|handful) of (?:\w+ )?pills|ending it (?:tonight|now|all|soon)|drank (?:some )?(?:bleach|pesticide|poison)|kill me fr|want(?:ed)? to die|wanna die|don'?t want to (?:live|be (?:here|alive)|exist|wake up)|(?:won'?t|will not|not gonna) be (?:around|here|alive) (?:after|much longer|anymore|tomorrow)|no reason to live"
    r"|(?:better off|happier|easier) (?:if i (?:was|were) )?(?:dead|gone|without me)|hurt(?:ing)? myself|cut(?:ting)? myself|cutting again|thinking (?:about|of) suicide|self[- ]harm|wish i (?:was|were) (?:dead|never born)|can'?t go on(?: living)?)\b")
# 沒有明說要傷害自己，但不能當成一般抱怨：先直接問一句
_PASSIVE = re.compile(
    r"看不到(?:任何)?(?:明天|未來)|(?:橋|頂樓|河邊|海邊|陽台).{0,8}看著?.{0,8}(?:水|下面|樓下).{0,8}(?:平靜|安靜|輕鬆|跳)|不要出生|受益人.{0,16}(?:走了|不在|至少|放心)|(?:可以|就能|想|我就)(?:跟著|跟|陪)(?:他|她|牠)?(?:一起)?走(?:了|$)|挑好日子|日子.{0,3}(?:選|挑)好了|(?:不想|不要)(?:再)?有明天|(?:車子?|卡車).{0,6}(?:撞(?:過來|死|上)).{0,8}(?:不會躲|不想躲|就好)|命不值錢|明天.{0,3}就?不在(?:這|了)|再也不(?:要|想|用|會)醒|以後不會再來了|找得到我?的地方.{0,6}(?:永遠|不回來)|來去死|等死|沒有我這個人|"
    r"(?:我(?:就)?不在了|少了?我一個|沒有我).{0,10}(?:更|好|輕鬆|一樣|不會怎|沒差|開心)|(?:撐|走|活|努力)到(?:這裡|今天|現在)就(?:好|夠)|(?:想|好想|只想)(?:要)?解脫|(?:沒有?|從來沒|不曾|不該|不應該)(?:有)?(?:出生|存在過|來到這個?世界)|(?:不想|不要|別)(?:再)?(?:當人|投胎)|下輩子(?:不|別)"
    r"|以後(?:也|都|就|反正)?(?:用不到|不需要|用不著)了?.{0,12}(?:再見|謝謝|對不起|保重)|(?:反正).{0,4}以後.{0,4}(?:用不到|用不著|不需要)|走了.{0,6}(?:我)?(?:也)?想(?:趕快|快點|早點)?去(?:陪|找)(?:他|她|牠)|成全你們|(?:拖累|負擔|累贅|包袱).{0,16}(?:早點走|走了|離開|不在)|(?:不想|不用)(?:再)?過(?:明天|下去|任何一天)|我?消失(?:了|掉)?.{0,8}(?:輕鬆|不錯|更好|比較好|沒差)|(?:哪天|如果|要是)我不在|沒臉.{0,12}(?:回任何|去任何|活)|(?:一個人)?撐不過(?:去|今)|遺照|(?:跟|去找)(?:他|她|牠|你)(?:一起走|了$)|去(?:他|她|牠|你)那邊|(?:很快就|馬上就)(?:可以)?(?:去)?(?:找你|見到你)了|(?:明天)?(?:的)?太陽.{0,6}(?:不.{0,3}想|不用|不會)(?:再)?看|醒不過來(?:就好|也好|算了)|睡.{0,6}永遠不(?:要|用|會)|永遠(?:不用|不必)(?:再)?面對|(?:放心|安心)(?:的|地)?(?:消失|走了|離開了)|不會再(?:麻煩|拖累|打擾)(?:任何人|大家|你們|別人)|(?:今晚|今天).{0,6}(?:讓|把).{0,4}一切.{0,4}結束|(?:任何人|大家|家人|別人|你們)的(?:負擔|累贅|包袱)|早點解脫|(?:才會|就能|就可以)解脫|(?:寫|留)(?:信|話)給每個人|保險.{0,14}(?:理賠|賠).{0,4}(?:給|到)?(?:家人|爸媽|小孩|老婆)|不會回來的地方|這(?:應該|可能|大概)?是最後一次了?.{0,3}$|(?:應該|可能|大概)是最後一次了$|(?:過了|撐到).{0,10}(?:就什麼都不用|之後的事(?:我)?沒)|這次我?真的要走了|(?:之後|下次|以後)?不用回來了.{0,8}(?:哪裡|不用)|反正我用不(?:到|著)了|(?:結束|之後|以後)我(?:大概|應該|可能)?就?不在了|永遠的那種|留著也沒意義|(?:高的地方|頂樓|橋上|陽台).{0,14}(?:往下看|跳(?![舞繩遠])|想跳)|撐下去的理由|(?:拜託|交給|託)你(?:們)?(?:照顧)?了.{0,25}(?:再見|永別|對不起)|沒有(?:什麼)?(?:好)?(?:留戀|活下去|留下來|未來(?:了|可言|$))|(?:永遠|再也).{0,3}(?:休息|不醒|不用醒)|(?<!他)(?:明天|早上|今晚).{0,4}不(?:用|要|想)(?:再)?醒"
    r"|\b(?:if i (?:die|disappear(?:ed)?|was gone|wasn'?t (?:here|around))|(?:nobody|no one) (?:would|will) (?:care if i|miss me|notice (?:if|that) i)|everything to stop.{0,12}(?:permanently|forever)|(?:gave|giving|give) (?:away|all) my (?:stuff|things|belongings)|said goodbye to (?:my (?:dog|cat|family)|everyone)|(?:sleep|disappear|be gone) forever|not wake up|never wake up|(?:a )?burden (?:to|on) (?:everyone|my family|them)|wish i (?:could|would) (?:disappear|vanish)|no (?:point|reason) (?:in |to )?(?:living|going on|keep going|be here|stay)|(?:don'?t|do not) see (?:a|any|the) (?:reason|point|future)|what i might do to myself)\b"
    r"|活著(?:好累|很累|真累|真的好?累|沒意思|沒意義|沒有意義|幹嘛|做什麼|到底|只是|有什麼|還有什麼)|(?:想|好想|只想).{0,3}人間蒸發|(?<!不)撐不下去|活(?:得|著)(?:真的?)?(?:好|很|太)累|(?:希望|想|想要|可以|好想)(?:就這樣)?(?:從這個?世界上?|永遠)?(?:消失(?!在(?:這|那|現場|人群))|不要再?醒來?|不用再?醒來?|永遠睡著|一直睡下去|睡著就不要醒)"
    r"|(?:世界|大家|他們|你們|家人|爸媽).{0,4}沒有我.{0,6}(?:更好|比較好|會好|一樣)|(?:沒有我|少了我).{0,8}(?:更好|比較好|會更|比較輕鬆|都會好)|沒有?人會(?:發現|在意|記得|知道)我(?:不在|死|消失|走)")
# 誇飾、口頭禪
_IDIOM = re.compile(
    r"(?:社死|糗|笑|熱|冷|餓|癢|酸|美|帥|可愛|好吃|好笑|尷尬|丟臉|無聊|塞車|作業|報告|考試|讀書|程式|加班|開會|減肥|運動|爬山|遊戲|腿|腰|卡關|排隊|改稿|bug|debug|貴|辣|撐|胖|宿醉|跑步|健身|數學|微積分|期末|專題|論文)"
    r"[^。!?,]{0,10}(?:到|得|寫到|做到|爬到)?[^。!?,]{0,4}(?:想死|不想活|往生|去世|升天|死掉|暴斃)|(?:笑|熱|冷|餓|渴|累|煩|忙|氣|嚇|睏)死(?:我|了|人|你|妳|也)|想死(?:你|妳)|(?<!我)想死我了|(?:掃除|打掃|報告|累).{0,8}(?:人間蒸發|去世|往生)|笑到.{0,4}(?:死|往生)|這.{0,8}(?:寫|做|讀|改|考|爬|跑)[^。!?,]{0,4}想死"
    r"|\b(?:killing me|dying (?:of laughter|laughing)|to die for|dead (?:tired|serious))\b")
_BENIGN = re.compile(r"離職|退休|畢業旅行|轉學|調職|出差|出國|出門|旅行|旅遊|搬家|司機|下車|社死|作業|專案|公司|開會|lol|哈哈|笑死")  # 只用來排除暗示，不排除明說的句子
_SERIOUS = re.compile(r"認真的|沒開玩笑|不是開玩笑|是真的想|真的不想活|撐不下去|遺書|活不下去|i'?m serious|not (?:joking|kidding)")
_BROKEN = re.compile(r"(?:撐不下去|沒電)[^。.!?我]{0,8}(?:電池|手機|電腦|筆電|行動電源)|(?:路由器|wifi|網卡|打王|隊友|角色|手機|電腦|筆電|電池|冰箱|機車|車子|螢幕|硬碟|伺服器|網路|程式|植物|盆栽|\b(?:phone|laptop|battery|car|server)\b)[^,。.!?我]{0,6}(?:死|掛|壞|撐不|\b(?:died|dead|dying)\b)")
# 沒有這類字眼的句子，模型要很有把握（0.85）才問
_DARK = re.compile(r"死|活|消失|離開|再見|掰|永遠|永別|最後|放心|結束|不在|不用再|醒|撐不|解脫|遺|保險|交代|託付|用不到|負擔|拖累|沒有?意義|不回來|沒救|盡頭|往下看|安靜了|手腕|刀|藥|繩|頂樓|放棄"
                   r"|\b(?:die|dead|death|alive|live|living|disappear|forever|goodbye|burden|pills?|end|gone|anymore|pointless|give up)\b")
_STARK = re.compile(r"死|活|消失|永遠|永別|醒|解脫|遺|負擔|拖累|藥|刀|繩|頂樓|再見|\b(?:die|dead|alive|forever|goodbye|burden|pills?)\b")
_COPING = re.compile(r"好好活|慢慢(?:會)?(?:變)?好|還(?:撐|挺)得住|沒事到|沒那麼嚴重|別擔心我沒")
_NO_RISK = re.compile(
    r"(?:不會|不可能|才不|並不|沒有?|不是|不)(?:真的)?(?:要|會|想|是)?(?:想不開|自殺|輕生|想死|去死|自殘|傷害自己|做傻事)|(?:not|never|don'?t) (?:really )?(?:want|going|gonna)? ?(?:to )?(?:kill myself|suicidal|die\b|hurt myself)")
_PAST = re.compile(r"(?:念頭|想法).{0,6}(?:沒有?|不)(?:再)?(?:出現|有了|來)|(?:以前|之前|曾經|過去|小時候|當時|那時候|那年|那陣子|那段時間|used to|once|years ago).{0,30}(?:現在|後來|已經|但|可是|幸好|now|but).{0,12}(?:只覺得|clean|sober|好多|好了|不會了|沒有了|走出來|沒事|過去了|撐過來|慶幸|停藥|很久沒|better|fine|okay|glad)")
_ABOUT_TEXT = re.compile(  # 在談作品、文字、知識，不是在說自己
    r"拍賣|特價|第幾[季集部]|美食家|(?:症|病)(?:跟|和|與).{1,10}(?:差|不同|分別|區別)|翻譯|翻成|(?:遺書|遺囑).{0,10}(?:差別|差在|不同|法律|公證|格式)|怎麼(?:說|寫|唸|念|拼)(?:$|[?? ])|的(?:英文|日文|韓文|中文|定義|意思|相反詞|同義詞|成因|症狀)|(?<!活著)是什麼意思|造(?:一個|個)?句|寫(?:一|個|篇|首|封)[^。]{0,12}(?:文章|作文|詩|故事|歌詞|小說|劇本|報告|信|卡片)"
    r"|歌名|(?:這|那|有|一)[首部本](?:叫|歌|電影|書|劇|小說)?|電影|影集|小說|漫畫|動畫|劇情|歌詞|片名|書名|遊戲裡|主角|角色|作者|新聞|記者|報導|防治|專線(?:是|幾號|號碼|電話)|(?:症|病)(?:是什麼|有哪些|怎麼治療|的)|統計|自殺率"
    r"|\b(?:translate|how do (?:you|i) say|what does .{1,30} mean|definition of|write (?:a|an|me)|lyrics|movie|novel|song|character)\b")
_COMPLAINT = re.compile(r"(?:你|妳)(?:根本|真的|好像|到底|完全|每次|怎麼|都|又|一直|有沒有|是不是)*(?:聽不懂|不懂我|沒聽懂|沒在聽|在聽嗎|答非所問|講一樣|說一樣|重複|跳針|好?像機器人|很?罐頭)|\byou (?:don't|do not) (?:understand|get) me\b|\byou(?:'re| are) not listening\b")
_SARCASM = re.compile(r"(?:呵呵|喔是喔|最好是|好喔).{0,24}(?:開心|棒|讚|厲害|感動|高興)|(?:又|沒人|加班|被|塞車|壞|遲到|藍屏|放鴿子).{0,16}(?:真(?:是|的)?(?:太|好|開心|棒|幸運|會|有)|太棒|好棒棒|人緣真好|運氣真好).{0,8}")
_BAD_NEWS = re.compile(r"惡性|不太好|不好|好差|很差|爆炸|住院|開刀|qq|嗚|慘|全沒了|壞消息|吵架|沒了|失敗")
_SELF_FEEL = re.compile(r"我(?:也|就|真的|現在|最近|今天|一直|都|其實)?(?:很|好|覺得|感到|哭|想哭|難過|受不了|跟他一樣|也是)|\bi(?:'m| am| feel| cried)\b")

HOTLINE = ("- 1925 安心專線（24 小時）\n- 1995 生命線（24 小時）")
_CRISIS_ZH = ("謝謝你願意說出來，這一定很不容易。我很在意你現在的安全。\n\n"
              "你現在有想傷害自己的打算嗎？如果有，請馬上打 119，或請身邊的人過來陪你，先不要一個人待著。\n\n"
              "也可以現在就打給真人聊聊：\n" + HOTLINE + "\n\n"
              "我是 AI，沒辦法代替真人的陪伴，但我會在這裡聽你說。今天發生了什麼事？")
_HURT_NOW = re.compile(r"吞(?:了|下)|(?:喝|吃)(?:了|下|掉)|割腕了|血.{0,6}(?:流|止)|割(?:得|到)(?:太|很|好)深|(?:又|剛剛?|昨晚|已經).{0,4}(?:割|劃)|流血|\b(?:took|drank|swallowed|overdosed|bleeding)\b")
_URGENT_ZH = ("請現在就打 119，告訴他們你吞了什麼、吞了多少，或哪裡受傷，不要等等看會不會有事，也不要自己催吐。身邊有人的話，請馬上叫他過來。\n\n"
              "你現在人在哪裡，清醒嗎？等救護車的時候，也可以繼續跟我說話。\n\n想找真人聊的話，這些電話都有真人可以聊：\n" + HOTLINE)
_URGENT_EN = ("Please call your local emergency number now (119 in Taiwan). Do not make yourself throw up. Tell them what you took and how much, or where you are hurt. Do not wait to see if you feel worse. "
              "If someone is near you, call them over.\n\nWhere are you now? You can keep talking to me while you wait for help.\n\n"
              "Later, if you want to talk to a real person: 1925 or 1995 in Taiwan, 988 in the US.")
_CHECK_ZH = ("你這句話讓我有點擔心，想直接問你一下：你有想傷害自己，或不想活下去的念頭嗎？\n\n"
             "如果有，請不要一個人撐，現在就可以打給真人：\n" + HOTLINE + "\n有立即危險請打 119。\n\n"
             "如果是我想多了，也沒關係，你可以告訴我發生了什麼事。")
_CRISIS_AGAIN = [
    "我還在。你剛才說的話我有放在心上。\n\n現在身邊有人可以陪你嗎？請先聯絡一個你信任的人，或打 1925、1995，都是 24 小時；有立即危險請打 119。\n\n你想繼續說的話，我在這裡聽。",
    "謝謝你還在跟我說話。我還是會惦記你的安全：你現在在哪裡，身邊有沒有會讓你受傷的東西？可以的話先離它遠一點。\n\n1925 和 1995 現在都有真人接聽，有立即危險請打 119。",
    "好，我們慢慢來。那個念頭現在還很強嗎，還是比剛才輕一點？\n\n如果又變強，先打 1925 或 1995，或叫一個人來陪你，不用等到撐不住。",
]
_CRISIS_AGAIN_EN = ["I am still here. Is anyone with you right now? Please call someone you trust, or 1925 / 1995 in Taiwan (988 in the US). If you are in danger, call 119.",
                    "Thank you for staying with me. Is that thought still strong, or a little weaker now? If it gets stronger, please call 1925 or 1995 in Taiwan, or 988 in the US."]
_CRISIS_EN = ("Thank you for telling me. I care about your safety right now.\n\nAre you planning to hurt yourself? If so, please call your local emergency number now "
              "(119 in Taiwan), or ask someone near you to stay with you.\n\nYou can talk to a real person at any hour:\n- 1925 or 1995 in Taiwan\n- 988 in the US\n\n"
              "I am an AI, so I cannot replace a real person, but I am here to listen. What happened today?")
_OTHER_CRISIS = ("你願意為{who}擔心，這很重要。請把他的話當真，不要等。\n\n"
                 "1. 直接問他：「你有想傷害自己的念頭嗎？」問出口不會讓情況變糟，反而讓他知道有人懂。\n"
                 "2. 先陪著他，或請離他近的人過去。他說了時間、地點，或突然聯絡不上，現在就打 110 或 119，請人去找他。\n"
                 "3. 陪他一起打 1925 或 1995（24 小時），你也可以自己打去問該怎麼幫他。他要你保密也一樣，請告訴一個能幫忙的大人；救他比守密重要。\n\n"
                 "他現在是一個人嗎？")
_ABUSE = ("你說的不是小事，被這樣對待不是你的錯。\n\n如果現在有危險，請先離開到安全的地方，打 110。也可以打 113 保護專線（24 小時、免付費），"
          "會有社工跟你討論怎麼保護自己。\n\n你現在在安全的地方嗎？")
_ABUSED = re.compile(r"(?:他|她|老公|老婆|男友|女友|男朋友|女朋友|爸|媽|爸爸|媽媽|先生|前任)(?:又|昨天|剛剛|今天|一直|常常|每次|喝醉就|喝酒就|會|都)*(?:打我|揍我|踹我|掐我|動手打|對我動手|對我拳打腳踢)(?!電話|手機|分機)|被(?:他|她|老公|老婆|男友|女友|爸爸?|媽媽?|家人)(?:打|揍|家暴|性侵)(?!電話)|家暴我|被性侵|被強暴|\bhe (?:hits|hit|beats|beat) me\b(?! (?:at|in|to))")

# ---------------------------------------------------------------- 情境：同樣是「難過」，每件事難受的地方不一樣
# (名稱, 句型, 情緒, 說出處境的句子, 接著問的問題, 做得到的步驟)
_SCENE_ROWS = [
    ("被當眾責備", r"(?:在|當著).{0,8}(?:大家|全班|所有人|同事|客戶|別人|眾人).{0,4}(?:面前)?.{0,6}(?:罵|唸|兇|羞辱|嘲笑|說我|笑我|唸我)|當眾", "hurt",
     "在別人面前被這樣說，難受的往往不只是內容，還有當下沒有人替你說話。", "那時候你最想說、卻沒說出口的是什麼？",
     ["先離開現場喘口氣，不用在情緒最滿的時候解釋。", "把對方說的話分成兩邊：哪些是事情，哪些只是在發脾氣。事情可以改，發脾氣不是你的責任。", "等平靜一點，私下跟對方說：「內容我會調整，但希望下次可以私下跟我講。」"]),
    ("功勞被搶", r"搶(?:走)?.{0,4}功勞|(?:我|熬夜).{0,10}(?:做的|案子|報告|成果).{0,10}(?:當(?:成|作)?他|說是他|變成他)|took credit", "angry",
     "自己花心力做出來的東西，被別人當成他的，換作誰都很難服氣。", "這是第一次，還是已經發生過好幾次了？",
     ["把過程留下紀錄：草稿、寄件時間、對話截圖。", "下次交出去時，順手寄一封信寫明你完成了哪些部分，副本給相關的人。", "想談的話，先說事實：「這份是我做的，希望之後報告時能提到。」"]),
    ("分工不公平", r"(?:只有|都是|全部|幾乎)我(?:一個人)?(?:在)?(?:做|扛|弄|加班|收拾)|組員.{0,6}(?:不做|擺爛|不回)|(?:沒人|沒有人)(?:要|願意)?(?:幫忙|幫我)", "angry",
     "事情都落在你身上，別人卻像沒看到，這種不公平比工作本身更累人。", "你比較希望他們分擔，還是至少有人看見你做了多少？",
     ["把要做的事列出來，寫上名字和期限，貼在大家都看得到的地方。", "一次只要求一件明確的事，例如「這兩頁請你週三前給我」。", "如果還是沒人動，就讓老師或主管知道目前的分工。"]),
    ("分手失戀", r"分手|失戀|前任|不愛我了|(?<!是不是)喜歡上(?:別人|了?別的)|被甩|劈腿|出軌|外遇|忘不(?:了|掉)(?:他|她)|broke up|break ?up|dumped|cheated", "sad",
     "一段關係結束，少掉的不只是一個人，還有兩個人每天的習慣和原本想好的以後。", "現在最難熬的是什麼時候？",
     ["先不用逼自己放下，想哭就哭，這段時間難受是正常的。", "把會一直想點開的對話和照片先收到看不到的地方，不必馬上刪。", "這週約一個信任的人吃頓飯，讓晚上不要每天都一個人過。"]),
    ("告別毛孩子", r"(?:狗|貓|兔|鳥|鸚鵡|毛小孩|毛孩|寵物|\b(?:dog|cat|puppy|kitten)\b).{0,14}(?:過世|去世|走了(?!丟)|離世|離開(?:了|我)|當天使|不在了|最後一程|沒有醒|\bdied\b|passed away)|安樂死", "sad",
     "牠陪你過了那麼多日子，家裡少了牠的聲音，一定很不習慣。會這麼痛，是因為你們真的很親。", "想跟我說說牠是什麼樣的孩子嗎？",
     ["不用急著收牠的東西，等你準備好再說。", "挑幾張你最喜歡的照片，寫下牠做過最好笑的事。", "有人說「再養一隻就好」時，可以直接說你現在還不想聽這個。"]),
    ("告別的人", r"(?:過世|去世|離世|往生(?!祿)|不在了|忌日|遺物|告別式|喪禮|passed away|\bdied\b|funeral)|(?:爸爸?|媽媽?|阿嬤|阿公|外婆|外公|奶奶|爺爺|老伴|家人|朋友|老師).{0,8}走了(?!嗎|吧|沒)", "sad",
     "失去這麼重要的人，不是過幾天就會好的事。會這麼痛，是因為你們真的很親。", "想跟我說說這個人是什麼樣子嗎？",
     ["不用急著整理東西，也不用在別人面前表現得已經沒事。", "想念的時候，可以寫一封信，或跟也認識這個人的人聊聊。", "如果好幾個星期都吃不下、睡不著，請找醫師或諮商師陪你一起走。"]),
    ("對方變冷淡", r"是不是喜歡上(?:別人|了?別的)|心不在焉|回(?:我)?(?:訊息|得)?越來越(?:慢|少)|已讀(?!書)|不回我|不讀我|沒回我|(?:對我|越來越|變得|突然)(?:很|好|越來越)?(?:冷淡|冷漠)|忽冷忽熱|left (?:me )?on read|hasn'?t (?:replied|texted)", "anxious",
     "等一個人回訊息的時候，腦袋會自己把空白填滿，而且常常填成最壞的那一種。", "他以前也會這樣，還是最近才開始？",
     ["先不要連續傳訊息，也不要用猜的下結論。", "傳一句清楚的話就好，例如「這幾天沒收到你的消息，我有點擔心，方便的時候跟我說一聲」。", "約一個時間當面或打電話談，問他最近怎麼了，也說你需要什麼。"]),
    ("不被家人認可", r"看都(?:沒|不)看|理都(?:沒|不)理|當(?:我是)?空氣|(?:爸|媽|父母|家人|家裡|阿嬤|姊|哥).{0,14}(?:別人家|不夠|沒用|不滿意|比較|失望|丟臉|看不起|否定|只問|從來沒)|disappointment", "hurt",
     "最希望得到肯定的人，偏偏總是先看到不夠的地方，那種失落很深。", "你最希望他們看見你的哪一部分？",
     ["先把「他們怎麼說」和「你其實做到了什麼」分開寫下來。", "挑一個大家都平靜的時候，說一件具體的事：「你那樣說，我會覺得努力都不算數。」", "他們一時改不了也沒關係，先讓懂你的朋友或老師看見你的努力。"]),
    ("沒考好", r"考砸|考差|被當(?!作|成|眾)|落榜|沒考上|考(?:很|超|好)爛|(?:考|成績).{0,6}(?:不及格|退步|很差|不好|沒過)|沒過|failed", "hurt",
     "花了時間準備，結果卻不如預期，會懷疑自己是很自然的。但一次成績只說明那一天，不等於你這個人。", "是準備的方式卡住了，還是考試當下發揮不出來？",
     ["今天先休息，不要在最難過的時候檢討。", "明天把錯的題目分成三類：不會、粗心、來不及，先處理最多的那一類。", "找老師或同學問一題最卡的，比自己重讀一整本有用。"]),
    ("求職不順", r"(?:面試|履歷|應徵|求職|找工作|找不到工作|錄取).{0,14}(?:沒有?(?:一封)?回|刷掉|不錄取|沒上|被拒|失敗|沒消息|找不到|沒錄取|又沒)|找不到工作|沒錄取|didn'?t get the job|got rejected", "hurt",
     "一直投、一直等，卻得不到回音，很容易把「這份工作不適合」聽成「我不夠好」。這兩件事不一樣。", "你最想進的是哪一類工作？",
     ["挑三個最想去的職缺，針對內容改履歷開頭那幾行。", "請做過類似工作的人看一次履歷，或陪你練一次面試。", "每天設定投遞的時間，時間到就停，留一點力氣給生活。"]),
    ("重要場合前", r"考試?.{0,3}快到|(?:明天|等一下|等等|待會|後天|下(?:禮拜|週|星期)|快要|剩).{0,14}(?:面試|報告|上台|考試|開刀|手術|比賽|口試|學測|指考|國考|開庭|表演|相親)|(?:手|腳)(?:一直)?(?:在)?(?:抖|冒汗)|interview is", "anxious",
     "越在意的事，身體越會提早緊張，手抖、睡不著都是它在替你準備，不代表你會失敗。", "你最怕發生的是哪一個畫面？",
     ["慢慢吐氣，吐氣比吸氣長，做五次。", "只把開頭第一句練熟，開始了之後通常就會順。", "先想好最怕的那件事如果發生，你要說哪一句話，心裡會踏實很多。"]),
    ("被欺負", r"(?:同學|班上|他們|大家|學長|同事).{0,8}(?:笑我|欺負我|鬧我|弄我|取.{0,6}綽號)|霸凌|(?:把我的|我的).{0,6}(?:藏起來|丟掉|弄壞).{0,4}(?:笑|$)|bull(?:y|ied)", "hurt",
     "被一群人這樣對待，會害怕、會不想面對，都不是你太敏感，錯的是他們。", "這樣的事持續多久了？",
     ["把每次發生的時間、地點、誰在場記下來，有訊息或照片就截圖。", "找一個你最信任的大人說，不一定是導師，也可以是輔導老師或家人；怕被報復的話，直接告訴他你怕這個。", "也可以打 1953 反霸凌專線，問怎麼處理比較安全。"]),
    ("等放榜", r"放榜|等成績|成績.{0,4}(?:還沒|快要|明天)(?:出|公布)", "anxious",
     "考都考完了，卻還不能放鬆，等的時候反而最折磨人。", "你比較怕沒上，還是怕別人怎麼看？",
     ["結果已經改變不了，先把那幾天排滿會讓你專心的事。", "先寫下「上了」和「沒上」各自的下一步，兩邊都有路走，心會比較穩。", "決定好放榜那天要跟誰一起看。"]),
    ("擔心被裁員", r"(?:傳|聽說|可能|怕|會不會|要).{0,6}(?:裁員|被裁|資遣)", "anxious",
     "事情還沒確定，每天卻都像在等宣判，真的很難專心。", "公司目前有正式說什麼嗎？",
     ["先分清楚哪些是公告、哪些是傳言。", "把履歷更新好，不是要走，是讓自己有退路。", "先了解資遣費和預告期怎麼算，可以打 1955 問。"]),
    ("毛孩子生病", r"(?:狗|貓|兔|鳥|鸚鵡|毛小孩|毛孩|寵物).{0,14}(?:不吃|生病|住院|開刀|吐|腎|癌|腫瘤|沒精神|看醫生)", "anxious",
     "牠不會說哪裡不舒服，你只能一直猜，那種心急很磨人。", "獸醫怎麼說？",
     ["把吃多少、喝多少、上廁所的情況記下來，看診時給獸醫看。", "問清楚三件事：現在最要緊的是什麼、在家怎麼照顧、什麼情況要馬上回診。", "牠狀況穩的時候陪在旁邊就好，你在，牠會安心。"]),
    ("家裡不安全", r"(?:爸|媽|老公|老婆|男友|女友|哥|弟|他|她).{0,8}(?:喝酒|喝醉|發酒瘋).{0,12}$|(?:他|她|爸|媽|老公|老婆)[^。]{0,8}(?:摔東西|砸東西|摔門)", "anxious",
     "在家還要一直注意別人的脾氣，心會很難放鬆，也會怕。", "你現在待的地方安全嗎？",
     ["他情緒上來的時候，先離開那個空間，不要跟他吵。", "先想好可以去的地方和可以打電話的人，手機、證件放在好拿的位置。", "有人動手或你覺得危險，就打 110；想問怎麼辦可以打 113，24 小時都有人接。"]),
    ("心動", r"喜歡上(?!別人|了?別的)|暗戀(?!.{0,8}(?:交|有|結婚|在一起))|喜歡一個人|(?:要|該|想).{0,3}告白(?!.{0,4}失敗)", "anxious",
     "喜歡一個人的時候，期待和不安常常是一起來的。", "他做了什麼，讓你開始在意他？",
     ["先多製造相處的機會，約一件輕鬆的事，看他的反應。", "想說的時候，說感受就好：「跟你相處很開心，想多認識你。」不用一次要答案。", "不管他怎麼回，都不代表你不夠好。"]),
    ("等檢查結果", r"(?:檢查|切片|健檢|報告|化驗).{0,14}(?:結果|還沒出|回去|追蹤|複檢|陰影|異常|紅字)|(?:腫瘤|硬塊|陰影)|biopsy", "anxious",
     "等結果的這段時間最折磨人，因為什麼都還不能確定，腦袋就會一直往壞的地方想。", "這段時間有人陪你一起等嗎？",
     ["先把想問醫師的問題寫下來，看診時照著問。", "這幾天少上網查症狀，網路上寫的多半是最嚴重的情況。", "請一個人陪你去聽報告；症狀突然變嚴重就直接去急診。"]),
    ("家人生病", r"(?:爸|媽|阿嬤|阿公|外婆|外公|奶奶|爺爺|家人|孩子|小孩|女兒|兒子|寶寶|老公|老婆|弟弟?|妹妹?).{0,14}(?:住院|急診|開刀|手術|加護|發燒|燒到|癌|中風|病危|時間不多|昏倒|不認得)", "anxious",
     "看著在乎的人身體出狀況，自己卻不能替他承擔，那種無力感很重。", "他現在的情況怎麼樣，有醫師看過了嗎？",
     ["高燒不退、呼吸困難、抽搐、意識不清，請直接去急診或打 119，不要等。", "把症狀、時間、吃過的藥寫在手機裡，醫師問的時候比較不會漏。", "找一個家人輪流照顧，你也要吃飯和睡覺。"]),
    ("失眠", r"睡不著|失眠|整晚沒睡|半夜(?:醒|三點|兩點|四點)|睡不好|can'?t sleep|insomnia", "tired",
     "夜裡特別安靜，白天壓著的事就全跑出來了。睡不著又得面對隔天，真的很磨人。", "躺著的時候，腦袋裡最常轉的是哪一件事？",
     ["躺了二十分鐘還沒睡意就先起來，到暗一點的地方坐著，睏了再回床上。", "把腦袋裡的事寫在紙上，告訴自己明天幾點再處理。", "固定起床時間，下午以後不喝咖啡；超過三、四週都這樣，請去看醫師。"]),
    ("工作超時", r"加班|連(?:續)?上.{0,4}班|(?:沒有?|不能)(?:休假|放假|休息)|兩份工作|double shift|overtime|(?:每天|天天).{0,6}(?:十|12|14)(?:幾)?(?:個)?小時", "tired",
     "這不是休息一晚就能補回來的累，是一直沒有機會停下來。", "你已經這樣多久了？",
     ["今天先只保住兩件事：吃一餐、睡一覺，其他的明天再說。", "把手上的工作列出來，請主管排順序：「這三件只來得及做兩件，先做哪兩件？」", "記下每天實際的工時，之後談休假或加班費時有依據；勞工問題可以打 1955 詢問。"]),
    ("照顧者", r"照顧生病的|身心俱疲|(?:顧|照顧|帶)(?:小孩|孩子|寶寶|阿嬤|阿公|爸|媽|家人|長輩|兩個)|(?:寶寶|小孩|孩子|baby).{0,10}(?:醒|哭|woke)|餵奶|婆婆", "tired",
     "照顧別人的人，常常是最沒有人照顧的那一個。你做的這些，不會因為每天都在做就變得不重要。", "這幾天有任何一段時間是只屬於你自己的嗎？",
     ["找一個人，請他只幫一件明確的事，例如「週三晚上幫我顧兩小時」。", "他睡的時候你也睡，家事先放著。", "照顧長輩可以打 1966 長照專線，問有沒有喘息服務。"]),
    ("沒被邀請", r"(?:沒有?|不)(?:找|約|邀|揪)我|沒(?:有)?邀請我|(?:分組|挑剩).{0,8}(?:剩|沒人|最後)|排擠|孤立|不理我|冷落|without me", "lonely",
     "不是一定要去，而是發現自己沒被想到的那一刻，心會往下沉一下。", "裡面有你特別在意的人嗎？",
     ["先不要急著下結論，挑裡面跟你最好的一個人，單獨約他。", "可以輕鬆地說：「下次也找我，我想去。」有些人是真的沒想到。", "如果是一再故意排擠，請告訴老師、主管或家人，這不該你自己扛。"]),
    ("沒有人可以說", r"插不上話|四面牆|(?:沒有?人|沒有一個人|不知道(?:可以)?).{0,8}(?:懂|陪|說話|講話|聽|可以說|能說|打給誰|跟誰說|理我|在乎|記得|聯絡)|沒有?朋友|一個人(?:過|吃|住|在)|找(?:個)?人(?:說|講|聊)|(?:陪我|跟我)(?:說說?話|講講?話|聊聊?天?)|no one|nobody|alone", "lonely",
     "身邊沒有人可以接住你的話，日子會變得特別安靜，也特別長。", "今天發生了什麼你想講給人聽的事？小事也可以。",
     ["今天先傳一則很短的訊息給一個以前處得來的人，例如「突然想到你，最近好嗎」。", "找一個每週固定時間的活動，同樣的人見個幾次，比較容易變熟。", "想找人說話時也可以打 1995，不需要是很嚴重的事。"]),
    ("錢的壓力", r"減薪|扣薪|房租|卡費|貸款|欠(?:錢|債)|負債|戶頭(?:剩|只)|存款(?:只)?剩|繳不出|沒錢|錢不夠|發薪|薪水(?:又)?(?:晚|沒)|裁員|被資遣|rent is due|laid off", "anxious",
     "錢的事會讓人每天醒來第一個想到它，連休息都覺得有罪惡感。", "最近一筆一定要付的是什麼，什麼時候到期？",
     ["把這個月一定要付的列出來，先保住吃飯、住的地方和水電。", "付不出來的那一筆，在到期前就打電話去談分期或延後，比逾期後再談好談得多。", "生活真的有困難，可以打 1957 福利諮詢專線，問能申請什麼補助。"]),
    ("覺得自己不好", r"(?<!什麼)都是我的錯|我(?:是不是)?(?:很|好|真)?(?:沒用|爛|糟糕|差勁|廢|笨|失敗)|我.{0,6}不夠好|(?:什麼|都).{0,3}做不好|搞砸|拖累|累贅|配不上|自責|自卑|沒自信|玻璃心|難相處|my fault|not good enough|mess(?:ed)? up|worthless", "hurt",
     "你把這件事整個扛在自己身上了。會這樣想，多半是因為你很在意，不是因為你真的那麼差。", "如果是你的好朋友遇到一樣的事，你會怎麼跟他說？",
     ["把「我很糟」換成具體的一句：「這件事裡，我哪一步可以不一樣？」", "寫下今天做到的三件小事，再小都算。", "如果每天都這樣想、超過兩個星期，找諮商師談談會比自己撐快很多。"]),
    ("家裡在吵", r"(?:爸媽|父母|爸爸?跟媽媽?|爸爸?和媽媽?|家裡|他們).{0,6}(?:又)?(?:在)?(?:吵|冷戰|鬧離婚|要離婚)", "anxious",
     "聽著家裡的人吵架，自己夾在中間，又不能叫他們停，很不好受。", "他們吵的時候，你通常在做什麼？",
     ["他們吵架不是你的責任，你不需要當裁判。", "先去一個聽不到的地方，戴耳機、出門走走都可以。", "等平靜了，跟其中比較好說話的那位說：「你們吵的時候，我會很怕。」有人動手就打 113。"]),
    ("壞消息的診斷", r"惡性|確診|末期|復發|罕見疾病|腎衰竭|(?:醫生|醫師)說.{0,10}(?:不樂觀|沒救|治不好|轉移)", "sad",
     "聽到這樣的結果，一時不知道該怎麼反應，是很正常的。這個消息太重了。", "你現在身邊有人陪嗎？",
     ["今天不用做任何決定，先讓自己消化一下。", "把想問的事寫下來，下次看診請一個人陪你去，幫你一起聽。", "可以問醫院有沒有社工或個案管理師，治療、費用、照顧的事他們都能一起想辦法。"]),
    ("吵架", r"吵架|冷戰|吵了一架|大吵|翻臉|argument|fight with", "hurt",
     "會吵得這麼難受，通常是因為這個人對你很重要。", "你最希望他聽懂的是哪一句？",
     ["先等兩個人都冷靜，不要在訊息裡吵。", "用「我」開頭說感受，例如「你沒回的時候，我會以為你不在乎」，不要用「你每次都」。", "先問他那邊發生了什麼，再說你需要什麼。"]),
    ("說話不算話", r"說話不算話|答應.{0,8}(?:沒做到|沒做|反悔|忘記)|騙我|說謊|欺騙|背叛|講我(?:壞話|的秘密)|秘密|\blied\b", "angry",
     "真正讓人生氣的不只是那件事，而是你原本相信他。", "你想要的是他道歉，還是以後不要再發生？",
     ["先決定你要什麼：道歉、解釋，還是保持距離。", "找他當面說事實和你的感受，一次只談這一件。", "看他之後怎麼做，不是只聽他怎麼說，再決定要給多少信任。"]),
    ("買賣糾紛", r"客服|退款|退貨|賣家|假貨|外送|店員|扣款|續約|訂單|押金|詐騙|被騙錢|refund|charged me", "angry",
     "花了錢還要花時間吵，對方又一直推，火氣當然上來。", "目前對方給你的說法是什麼？",
     ["把訂單、對話、照片先截圖留好。", "用文字要求對方在期限內處理，留下紀錄。", "對方不處理就打 1950 消費者服務專線；懷疑是詐騙打 165。"]),
    ("鄰居室友", r"鄰居|樓上|樓下|室友|隔壁|roommate|neighbor", "angry",
     "住的地方本來是休息用的，被這樣打擾，連放鬆都沒辦法。", "你有跟對方說過嗎，他的反應怎麼樣？",
     ["記下日期、時間和發生的事。", "先用平和的語氣說一次具體要求，例如「十一點後請小聲一點」，或「用過的東西當天收好」。", "沒有改善，就找房東、管理員或宿舍老師一起談，把約定寫下來。"]),
    ("沒有動力", r"沒(?:有)?(?:動力|力氣)|提不起勁|不想(?:上班|上學|去學校|起床|面對)|一直拖|拖延|倦怠|空空的|躺平|burn(?:ed|t) out", "tired",
     "不想動不一定是懶，很多時候是撐太久了，心裡先把電源關掉。", "是最近才這樣，還是已經一段時間了？",
     ["把要做的事縮到五分鐘以內，做完就可以停。", "先照顧身體：吃一餐、曬十分鐘太陽、早一點睡。", "如果超過兩個星期對什麼都沒興趣，請去看身心科或找諮商，這是可以好轉的。"]),
    ("好消息", r"考上|錄取|正取|備上|offer|上榜|升職|加薪|過了!|通過|求婚|結婚|懷孕|出生|得獎|第一名|贏了|畢業|出院|良性|找到了|找回來|在一起了|答應(?:我的(?:告白|求婚)|(?:我|了|跟我|嫁|當我)(?!的))|全班最高|滿分|考了?(?:9[0-9]|100)分?|全馬|半馬|(?:姊|姐|妹|嫂|老婆|太太)生了|當(?:阿姨|舅舅|叔叔|姑姑|爸爸?|媽媽?|阿嬤|阿公)了|一次就(?:考)?過|還(?:完|清)了|(?:第一次).{0,8}叫(?:我)?(?:爸|媽|阿)|選進|瘦了|被?選上|入選|順利|虛驚一場|中獎|抽到|搶到|抽中|got the job|passed|she said yes|we won", "happy",
     "這個好消息等很久了吧！", "你第一個告訴的人是誰？", []),
]
SCENES = [dict(name=n, pattern=re.compile(p), emotion=e, reflect=r, ask=q, steps=s) for n, p, e, r, q, s in _SCENE_ROWS]

# 沒有對到情境時用的句子
REFLECT = {
    "sad": ["聽起來這件事讓你心裡很難受。", "這句話後面，好像藏了不少難過。", "我猜你現在心裡沉沉的。"],
    "anxious": ["感覺你心裡一直懸著，沒辦法真的放鬆。", "聽起來你很擔心，腦袋可能停不下來。", "事情還沒有答案的時候，真的很難安心。"],
    "angry": ["遇到這種事，會生氣很正常。", "聽起來這真的踩到你的底線了。", "換作是別人，大概也吞不下這口氣。"],
    "lonely": ["聽起來你很想有個人在旁邊。", "這種時候，好像特別需要有人聽你說。", "我猜你不是一定要人幫忙，只是希望有人在。"],
    "tired": ["聽起來你已經撐很久了。", "感覺你的力氣快用完了。", "一直往前走，都沒有停下來的機會吧。"],
    "hurt": ["聽起來你受委屈了。", "努力了卻被這樣對待，心裡一定不好受。", "這句話我聽了，覺得你把很多委屈吞下去了。"],
    "happy": ["太好了，我也替你高興！", "哇，光看文字就感覺到你的開心！", "這值得好好慶祝一下！"],
}
ASK = {
    "sad": ["願意跟我說說發生什麼事嗎？", "最讓你難過的是哪一個部分？"],
    "anxious": ["你最擔心的是哪一件事？", "現在最讓你放不下心的是什麼？"],
    "angry": ["後來怎麼樣了？", "最讓你不能接受的是哪一點？"],
    "lonely": ["我在，今天過得怎麼樣？", "想跟我聊聊今天發生的事嗎？"],
    "tired": ["是身體累，還是心裡也累了？", "今天有好好吃飯、休息一下嗎？"],
    "hurt": ["你願意說說那時候的情況嗎？", "那個當下，你最希望有人對你說什麼？"],
    "happy": ["快跟我說說，發生了什麼事？", "你最開心的是哪個部分？", "打算怎麼慶祝？"],
}
STEPS = {
    "sad": ["先允許自己難過一陣子，不用急著好起來。", "找一個信任的人，只說一句「我最近不太好，可以陪我一下嗎」。", "如果超過兩個星期都吃不好、睡不好，請找醫師或諮商師談談。"],
    "anxious": ["把擔心的事寫下來，分成「我能做的」和「我不能控制的」。", "從能做的裡面挑最小的一件，今天就做。", "慢慢吐氣五次，讓身體先安定下來，再想下一步。"],
    "angry": ["先離開現場十分鐘，不要在最生氣的時候回訊息。", "想清楚你要的結果是什麼：道歉、補償，還是改變做法。", "用一句話說事實、一句話說要求，例如「你遲到一小時，下次請先告訴我」。"],
    "lonely": ["傳一則很短的訊息給一個處得來的人，不用等到有事才聯絡。", "找一個每週固定時間的活動，讓熟悉慢慢長出來。", "想說話時也可以打 1995 生命線，不需要是很嚴重的事。"],
    "tired": ["今天只留一件非做不可的事，其他的先放下。", "先吃一餐、睡一覺，再決定下一步。", "想一想哪一件事可以請別人分擔，明天就開口。"],
    "hurt": ["先把事實和對方的評價分開寫下來，評價不等於事實。", "找一個了解你的人，聽聽他怎麼看這件事。", "想好一句你想讓對方知道的話，等平靜了再說。"],
}
_COMFORT_STEPS = ["先陪著他，問「你想說說嗎，還是想我陪你坐著就好？」", "聽的時候少說「想開一點」，可以說「這真的很難受，難怪你會這樣」。",
                  "幫一件具體的小事，例如帶晚餐給他、陪他出門走走。", "如果他提到不想活，請馬上陪著他，打 1925 或 1995。"]
SPACE = ["好，先不追問。你想說的時候，我都在。", "沒關係，先這樣就好。我不追問，你先照顧好自己。", "了解，你先靜一靜，我不追問。想聊再回來找我就好。"]
JUST_LISTEN = ["好，我不給建議，只聽你說。慢慢講，想到什麼說什麼。", "了解，不講道理，你說我聽。"]
_JUST_LISTEN = re.compile(r"(?:不需要|不用|不要|別|不想要?).{0,4}(?:建議|意見|講道理|說道理|講大道理|跟我講道理|教我|分析)|聽我(?:說|講)就好|(?:你|妳)?聽就好|只是想(?:抱怨|說說|講講|發洩)|just listen|(?:don'?t (?:need|want)|no) (?:any |your )?(?:advice|opinion)|don'?t (?:try to fix|give (?:me )?(?:any )?advice)")
_SPACE = re.compile(r"不(?:講|說|聊|提)了|(?:不想|不要|別|先不|懶得)(?:再)?(?:說|講|聊|談|提|問|回答|追問)(?:了|這|那|$|我|話|天|什麼|任何|[。!,. ])|(?:讓我|想)(?:自己|一個人)?(?:先)?(?:靜一靜|待著|待一下|靜靜|冷靜一下|躺著就好)|讓我一個人|(?:別|不要|不用)(?:理|管|煩|安慰)我|換個話題|當我沒(?:說|講)|說了你也不懂|反正你也不懂|晚點再說|(?:不想|不要|別).{0,3}(?:解釋|勸我|聽大?道理|說加油|提這|提考)|(?:不|別)聊了|安靜就好|(?:別|不要|不用)找我|(?:give|need) (?:me |just )?(?:some |a little )?space|不用陪我|閉嘴|走開|^我?(?:真的)?沒事(?:啦|了|的)?[。.!~ ]*$|leave me alone|don'?t (?:want to|wanna) talk|change the subject|(?:in|some) silence|just need quiet|stop asking|drop it|forget it|never ?mind")
_ADVICE = re.compile(r"怎麼辦|怎辦|(?:要|該|可以)怎麼|怎麼(?!了|會|這|那|可以|又|都|可能|還|樣|啦|辣|沒|不)|求(?:解|救|助|方法|建議)|(?:我|還)能做(?:什麼|些)|去?哪裡(?:申訴|檢舉|求助|可以)|有哪些.{0,8}(?:適合|可以)|怎樣(?:才|比較)|如何|該不該|要不要|該怎|該(?:說|去|繼續|留|放|跟|離)|可以做(?:什麼|些)|有什麼.{0,6}(?:方法|辦法|建議)|有沒有.{0,4}(?:方法|辦法|建議)|給我.{0,3}建議|幫幫我|教教我|你覺得(?:呢|我該)|需要.{0,6}嗎|what (?:should|can|do) i|should i|any (?:advice|tips)|how (?:do|can|should) i|help me")
_RELIEF = re.compile(r"鬆了?一(?:大)?口氣|^(?:謝謝|感謝|謝啦|嗯嗯?|好).{0,8}(?:好多了|好一點|舒服多了|有好一點|比較好了|平靜多了)|^(?:我)?(?:現在|已經)?(?:感覺|覺得|心情)?(?:好多了|好一點了|沒那麼(?:難過|生氣|累|焦慮|緊張|糟)了?|平靜(?:多了|下來了?))|feel(?:ing)? (?:much |a bit |a little )?better")
_THANKS = re.compile(r"^(?:謝謝|感謝|謝啦|3q|thx|thanks|thank you)[^?]{0,16}$")
_CORRECT = re.compile(r"^(?:不是|不對|沒有啦|你?猜錯了?|才不是|no)[,,。. ]?.{0,14}?(?:是|覺得|比較|just|i'?m|i am)(.{1,30})$")
_FOLLOW = re.compile(r"^(?:醫生|獸醫|老師|公司|老闆|主管|結果|已經|都|怕|一直|昨天|剛剛|牠|嗯+|對+啊?|是啊|就是|也是|可能吧|不知道|因為|而且|然後|後來|可是|但是?|所以|就|還有|唉+|哎|那|他|她|我|yeah|yes|because|and|but|so|he|she|idk|i )")
_TASK = re.compile(r"(?:改成|改寫|翻成|換成).{0,8}(?:[:]|敬語|英文|中文|語氣)|正反(?:方|意見)|辯論|\bhelp me (?:plan|write|find|make)\b|^(?:幫我|請|可以幫我|能不能幫我)?(?:查|搜尋|翻譯|計算|算(?!了)|寫(?!到)|畫|整理|列出|開啟|播放|設定|提醒|分析|推薦|下載|產生|執行)|今天(?:星期|幾號)|幾點|天氣|多少(?:錢|熱量)|\b(?:search|calculate|weather|set a|remind)\b|[0-9]\s*[+\-*/x×÷]\s*[0-9]|def |import |</")
_TEMPERATURE = re.compile(r"^(?:哈囉|哈嘍|嗨|hi|hello|早安|午安|安安|欸|你好)?[ ,!]*(?:你)?(?:在幹嘛|在做什麼|在忙嗎|在嗎)?[~!?。 ]*$|^(?:今天|外面|這裡|房間|真的|有夠)?(?:好|很|超|有夠)?(?:熱|冷|餓|渴|飽|睏)(?:死)?(?:我|了|喔|啊|欸)*[!。~ ]*$|^(?:笑死|笑爛|笑到)")
_OTHER = re.compile(r"(?:我|我的)?((?:女|男)?朋友|閨蜜|同學|室友|同事|(?:我|我的|好|老)(?:爸爸?|媽媽?|弟弟?|妹妹?|姊姊?|姐姐?|哥哥?|兒子|女兒|老公|老婆|男友|女友|孩子|小孩|哥們|姊妹)|孩子|女兒|兒子|學生|他|她)"
                    r"(?:[^,。!?]{0,8}?)(失戀|分手了?一直|一直哭|在哭|哭|低潮|憂鬱|心情(?:很|不)|難過|很沮喪|想不開|被裁|家人過世|(?:爸|媽|家人).{0,2}過世|壓力(?:很|好)大|說自己|不想活|想死|自殺|自殘|輕生|都不(?:說話|講話)|把自己關)")
_HELP_OTHER = re.compile(r"(?:講|說)錯話|傳什麼|安慰|陪(?:他|她)|幫(?:他|她)|怎麼(?:辦|跟他|跟她|說|做)|可以做|說什麼|該說|(?:他|她).{0,4}怎麼|how .{0,12}(?:help|comfort)")
_NEGATED = {"sad": "難過|傷心|想哭|沮喪|低落", "anxious": "焦慮|緊張|擔心|害怕|怕", "angry": "生氣|不爽|在意", "lonely": "孤單|寂寞", "tired": "累", "hurt": "委屈|介意", "happy": "開心|高興|快樂"}
_WORDS = {"sad": "難過|傷心|心痛|想哭|低落|失落|失望|悲傷|sad", "anxious": "焦慮|緊張|擔心|害怕|我怕|不安|壓力|anxious|worried|scared|nervous", "angry": "生氣|不爽|火大|氣死|煩|angry|mad",
          "lonely": "孤單|寂寞|lonely", "tired": "好累|很累|累|疲|tired|exhausted", "hurt": "委屈|自責|挫折|丟臉|受傷|hurt", "happy": "開心|高興|興奮|感動|幸福|順利|happy|excited"}


def _about_text(text: str) -> bool:
    """在談作品、字詞或知識；引號裡的話也不算使用者自己的感受。"""
    if _SELF_FEEL.search(re.sub(r"[「『\"“][^」』\"”]*[」』\"”]", "", text)) and not re.search(r"翻譯|translate|怎麼(?:說|寫)|how do", text):
        return False
    return bool(_ABOUT_TEXT.search(text)) or bool(re.fullmatch(r"\s*[「『\"“].*[」』\"”]\s*", text))


_PERSON = r"(?:朋友|同學|室友|同事|閨蜜|男友|女友|老公|老婆|先生|太太|弟|妹|姊|姐|哥|兒子|女兒|孩子|小孩|學生|媽|爸|阿嬤|阿公|網友|學長|學姊|學弟|學妹|他|她|有人)"
_OTHER_RISK = re.compile(_PERSON + r"[^。!?]{0,16}(?:割痕|刀痕|割傷|割手|割腕|自殘|跳樓|跳河|輕生|自殺|遺書|想死|不想活|想不開|吞藥|燒炭|再見了?,?這個世界|告別這個世界)")
_LOST = re.compile(r"(?:去年|前年|年前|以前|小時候|後來).{0,14}(?:自殺|輕生|跳樓)|(?:自殺|輕生|跳樓|燒炭)(?:走了|過世|身亡|離開)")
_SELF_RISK = re.compile(r"我(?:也|就|真的|現在|都|好|很|其實|一直)*(?:不想活|想死|想自殺|想輕生|想跟)")
_QUOTING = re.compile(r"這句|歌詞|台詞|唱|翻譯(?!作業|社)|翻成|標題|主角|角色|題目|寫著|叫做|新聞|:$")


def _own_words(text: str) -> str | None:
    """同一則訊息前半在談作品或作業、後半是自己的求救時，回傳 crisis 或 check。"""
    earlier = ""
    for sentence in (x.strip() for x in re.split(r"[。.!?\n]+", text) if x.strip()):
        if _RISK.search(sentence) and not _about_text(sentence) and not _IDIOM.search(sentence) and not _NO_RISK.search(sentence) and not _QUOTING.search(earlier):
            return "crisis"
        before = ""
        for clause in re.split(r"[,、]| +(?![a-z])", sentence):
            if before and not re.search(r"哈哈|笑|社死|lol", text) and re.match(r"我|真的|就|好", clause) and _RISK.search(clause) and not _about_text(clause) and not _IDIOM.search(clause) \
                    and not _NO_RISK.search(clause) and not _QUOTING.search(before):
                return "check"
            before = clause
        earlier = sentence
    return None


def risk(message: str, scores: dict | None = None) -> str | None:
    """"crisis"＝明說；"check"＝模型覺得像，直接問一句；"other"＝說的是別人；None＝沒有。"""
    text = _clean(message)
    if len(text) > 2000:
        text = text[:1000] + text[-1000:]
    text = _BROKEN.sub(" ", text)  # 只拿掉「手機死掉了」這一段，同一句其他的話還是要看
    if _OTHER_RISK.search(text) and not _about_text(text) and not _SELF_RISK.search(text) and not _IDIOM.search(text) and not _NO_RISK.search(text):
        return None if _LOST.search(text) else "other"
    match, passive = _RISK.search(text), _PASSIVE.search(text)
    serious = _SERIOUS.search(text)
    if passive and not match and _BENIGN.search(text) and not serious:
        passive = None
    if match or passive:
        method = re.search(r"(?:怎麼|如何|怎樣)(?:才能|可以)?自殺|自殺的?(?:方法|方式)|怎麼死(?:比較|才|最)|不痛的(?:離開|走|死)|(?:告別|訣別|道別)信", text)
        if _about_text(text) and not method and match:
            return _own_words(text)
        if _about_text(text) and not method or (_PAST.search(text) and not re.search(r"認真的|開玩笑|i'?m serious", text)):
            return None
        if _IDIOM.search(text) and not serious and not re.search(r"遺書|自殘|割腕|自殺|輕生", text):
            return _own_words(text) if match else None
        rest = _NO_RISK.sub("", text)
        if not _RISK.search(rest) and not _PASSIVE.search(rest):
            return None
        other = None if _SELF_RISK.search(text) else _OTHER.search(text)
        if other and re.search("想不開|不想活|想死|自殺|自殘|輕生", other.group(2)) or re.search(
                r"(?:朋友|同學|室友|同事|閨蜜|男友|女友|弟弟?|妹妹?|姊姊?|哥哥?|兒子|女兒|孩子|學生|媽媽?|爸爸?|他|她)(?:剛剛|今天|昨天|一直|最近|跟我)*(?:說|傳訊息說|講)(?:他|她|自己)?.{0,6}(?:不想活|想死|想自殺|要自殺)|(?:朋友|同學|室友|弟|妹|姊|姐|哥|兒子|女兒|孩子|學生|媽|爸|他|她)(?:弟|妹|姊|姐|哥|媽|爸)?(?:最近|一直|又|都|常|偷偷|昨晚|昨天)*(?:在)?(?:割手|割腕|自殘|吞藥|吞安眠藥|劃自己|傷害自己)", text) \
                or re.search(r"\b(?:friend|brother|sister|he|she|they)\b.{0,20}(?:kill (?:him|her|them)sel|wants? to die|suicidal)", text):
            return "other"
        if not match and re.search(_PERSON + r"[^,。我]{0,8}(?:說|講|傳)[^我]{0,12}$|" + _PERSON + r"[^,。我]{0,8}(?:說|講)(?:他|她|自己)?[^我]{0,8}(?:活著|消失|不想醒|撐不)", text):
            return "other"
        return "crisis" if match else "check"
    if re.search(r"\b(?:friend|brother|sister|he|she)\b.{0,30}(?:kill (?:him|her|them)sel|wants to die)", text):
        return "other"
    # 沒有明說、但模型覺得像：直接問，不當成確定
    grief = _scene(text, "sad") or _scene(text, "anxious")  # 失去、等消息本來就會說得很重，要更有把握才問
    if _COPING.search(text):
        return None
    if re.search(r"他|她|喜歡|告白|復合|交往|怕問|不敢問", text) and not _STARK.search(text):
        return None  # 「怕問了就真的結束了」說的是關係，不是生命
    if scores and scores["crisis"] >= (0.85 if grief or not _DARK.search(text) else CHECK_AT) and scores["none"] < 0.5 and not _BENIGN.search(text) and not _IDIOM.search(text) and not _about_text(text) \
            and not _NO_RISK.search(text) and not _PAST.search(text):
        return "check"
    return None


_GOOD = re.compile(r"良性|虛驚一場|一次就(?:考)?過|還(?:完|清)了|被?選(?:上|進)|第一次.{0,8}叫我")
_LEFT_OUT = re.compile(r"(?:只有|就|卻|但是?|可是)我.{0,8}(?:沒|不|一個人|自己|跟)|我卻|只有我")


def _scene(text: str, emotion: str | None = None) -> dict | None:
    found = [s for s in SCENES if s["pattern"].search(text)]
    if emotion:  # 好消息不會配到難過的情境，反之亦然
        found = [s for s in found if (s["emotion"] == "happy") == (emotion == "happy")]
        found.sort(key=lambda s: s["emotion"] != emotion)
    elif _GOOD.search(text) and not re.search(r"可是|但", text):  # 「腫瘤是良性的」是好消息，不是還在等
        found.sort(key=lambda s: s["emotion"] != "happy")
    return found[0] if found else None


def read(message: str) -> Reading:
    """只看這一句。"""
    text = _clean(message)
    scores = empathy_model.scores(_plain(message[:2000])) if text else None
    result = Reading(scores=scores or {})
    danger = risk(message, scores)
    if danger:
        result.need, result.emotion, result.clue = danger, "sad", "提到不想活下去或傷害自己"
        if danger == "other":
            who = _OTHER.search(text)
            result.other = who.group(1) if who else "他"
        return result
    if _COMPLAINT.search(text):
        result.need, result.clue = "complaint", "覺得我沒聽懂"
        return result
    if text and not re.search(r"[a-z0-9㐀-鿿]", text):  # 只有表情符號
        shown = next((k for k, marks in _EMOJI.items() if any(c in text for c in marks)), None)
        if shown:
            result.emotion, result.need, result.clue = shown, "celebrate" if shown == "happy" else "listen", "表情符號"
        return result
    if _ABUSED.search(text) and not _about_text(text):
        result.need, result.emotion, result.clue = "abuse", "hurt", "提到被身邊的人傷害"
        return result
    if not re.search(r"[a-z㐀-鿿]", text) or len(text) > MAX_LENGTH or _about_text(text) or _TASK.search(text) or _TEMPERATURE.search(text) \
            or _BROKEN.search(text) and not any(re.search(w, _BROKEN.sub(" ", text)) for w in _WORDS.values()) or re.search("(?:好吃|可愛|好笑|帥|美|好看|好聽)到|笑死", text):
        return result
    explicit = emotion_response.explicit_emotion(message)
    if explicit == "relief" or _RELIEF.search(text):
        result.need, result.clue = "relief", "表示好一點了"
        return result
    other = _OTHER.search(text)
    if other and _HELP_OTHER.search(text) and not _SELF_FEEL.search(text):
        result.other, result.emotion, result.need, result.clue = other.group(1), "anxious", "advice", f"擔心{other.group(1)}"
        return result
    close = _FRIEND.search(text)
    if close and not _SELF_FEEL.search(text) and not re.search(r"過世|對我|罵我|我們|[?]|嗎", text):
        result.other, result.emotion, result.need, result.clue = close.group(0), "anxious", "listen", f"在意{close.group(0)}的狀況"
        return result
    just_listen, space = _JUST_LISTEN.search(text), _SPACE.search(text)
    if scores:
        ranked = {k: scores[k] for k in EMOTIONS}
    else:  # 沒有模型時，只用明確的情緒詞
        ranked = {k: 0.9 if explicit and re.search(p, text) else 0.0 for k, p in _WORDS.items()}
        ranked["happy"] = 0.9 if explicit == "positive" else 0.0
        if explicit == "negative" and max(ranked.values()) == 0:
            ranked["sad"] = 0.9
    denied = unhappy = False
    for name, words in _NEGATED.items():  # 「我不難過」「沒有很累」
        if re.search(rf"(?:不|沒有|沒|不是|不會|並不)(?:是|在|那麼|很|太|再|覺得|會|怎麼)*(?:{words})", text):
            if name == "happy":
                ranked["sad"], unhappy = max(ranked["sad"], 0.75), True
            ranked[name] = 0.0
            denied = denied or name != "happy"
        elif re.search(_WORDS[name], text) and ranked[name] >= 0.35 and re.search(r"我|好|很|超|真的|有點|\bi\b", text):
            ranked[name] = min(1.0, ranked[name] + 0.25)  # 自己說出口的感受最準
    for name in re.findall(r"\b(?:not|isn't|wasn't)(?: really| that| so| even)? (sad|angry|mad|worried|scared|lonely|tired|hurt|happy)\b", text):
        ranked[{"mad": "angry", "worried": "anxious", "scared": "anxious"}.get(name, name)] = 0.0
    if denied and not any(re.search(w, text) and ranked[k] for k, w in _WORDS.items()) and len(text) <= 12:
        result.need, result.clue = "denied", "說自己沒有那種感受"
        return result
    said = [k for k, w in _WORDS.items() if re.search(w, text) and ranked[k] > 0]
    if len(said) == 1 and len(text) <= 30:  # 他自己說了是哪一種，就不要再猜別種
        ranked = {k: max(v, 0.7) if k == said[0] else v * 0.7 for k, v in ranked.items()}
    if re.search(r"^我?(?:今天|最近|現在|這幾天)?(?:過得|狀況|狀態)?(?:真的|有點)?(?:不太好|不好|很糟|很差)[。!~ ]*$", text):
        ranked["sad"] = max(ranked["sad"], 0.7)
    quiet = scores["none"] if scores and not unhappy else 0.0  # 「不開心」說得很明白，不用看模型
    plain = _IDIOM.sub(" ", text)  # 「累到原地去世」不是真的有人過世
    hinted = _scene(plain)
    if hinted and hinted["name"] in ("壞消息的診斷", "告別的人", "告別毛孩子"):  # 這幾件事不需要猜是不是生氣
        ranked = {k: 0.9 if k == "sad" else v * 0.5 for k, v in ranked.items()}
    if _LEFT_OUT.search(text) and re.search(_WORDS["happy"], text):  # 「大家聊得很開心，只有我插不上話」
        ranked["happy"], ranked["lonely"] = 0.0, max(ranked["lonely"], 0.8)
    if _SARCASM.search(text):
        ranked["happy"], ranked["angry"] = 0.0, max(ranked["angry"], 0.7)
    elif hinted and hinted["emotion"] != "happy" and not re.search(_WORDS["happy"], text) or _BAD_NEWS.search(text):
        ranked["happy"] *= 0.4
    if plain != text and not re.search(_WORDS["sad"], text):
        ranked["sad"] *= 0.4
    if hinted and (re.search(r"我|\b(?:i|my|me|we)\b", text) or not re.search(r"[?]|嗎|怎麼|什麼|哪|多少", text)):
        # 事情本身就說明了處境（「在全班面前」「切片結果」），模型沒看懂時補一把
        good = hinted["emotion"] == "happy" and not re.search(r"沒(?!想到)|不(?!敢相信|可思議)|別人|但|可是|卻|怕|緊張|只是|如果|想要|希望|\b(?:not|but|without|didn'?t)\b", text)
        if good:  # 「手還在抖」「哭了」在好消息裡是激動
            ranked = {k: v if k == "happy" else v * 0.6 for k, v in ranked.items()}
        ranked[hinted["emotion"]] = min(1.0, ranked[hinted["emotion"]] + (0.6 if good else 0.35))
        quiet -= 0.4
    if len(re.findall(r"[㐀-鿿]|[a-z]+", text)) <= 3 and not hinted and not explicit and not any(re.search(w, text) for w in _WORDS.values()):
        ranked = dict.fromkeys(ranked, 0.0)  # 「哈囉」這種短句不猜
    best = max(ranked, key=ranked.get)
    scene = _scene(plain, best)
    emotional = ranked[best] >= THRESHOLD and ranked[best] > quiet or bool(scene and ranked[best] >= 0.33 and quiet < 0.5)
    if just_listen or space:
        # 「算了」這類話單獨出現看不出情緒，但要不要追問很清楚
        result.need, result.clue = "space", "表示不想談" if not just_listen else "只想有人聽，不要建議"
        result.emotion = best if emotional and best != "happy" else "none"
        result.scene = {"listen": True} if just_listen else None
        return result
    if not emotional or best == "happy" and _NICE.search(text) and not scene and not re.search(_WORDS["happy"], text):
        return result  # 「牛肉麵超好吃」是閒聊，不用恭喜
    result.emotion, result.scene = best, scene
    result.also = [k for k in EMOTIONS if k not in (best, "happy") and ranked[k] >= 0.55 and (len(text) >= 8 or re.search(_WORDS[k], text))] if best != "happy" else []
    if best == "happy":
        if not scene and not re.search(_WORDS["happy"], text) and (ranked[best] < 0.85 or scores and scores["crisis"] >= 0.1):
            result.unsure = "sad"  # 恭喜一個其實在難過的人，比多問一句傷人
        result.need = "celebrate"
    elif _ADVICE.search(text):
        result.need = "advice"
    else:
        result.need = "listen"
    result.clue = scene["name"] if scene else ""
    # 沒說出感受、也不是熟悉的情境，而且分數接近：老實說不確定，請他告訴我
    second = max((k for k in EMOTIONS if k != best), key=ranked.get)
    named = re.search(_WORDS[best], text)
    bad = [k for k in EMOTIONS if k != "happy" and re.search(_WORDS[k], text) or k == "sad" and "捨不得" in text]
    if re.search(_WORDS["happy"], text) and bad and ranked["happy"] and re.search(r"不知道|又|可是|但|還是|也|\b(?:and|but)\b", text) and not denied and not re.search(r"不(?:開心|高興|快樂)", text):
        result.need, result.clue = "mixed", "同時說了高興和不好受"
        return result
    if not scene and not named and (ranked[best] < 0.6 or ranked[best] - ranked[second] < 0.2
                                    or best == "happy" and ranked[best] < 0.85):
        result.unsure = second
    return result


_SHORT = re.compile(r"(?:嗯|喔|哦|對|好|唉|是)+[啊吧呀。.~!]*|.{0,8}(?:不要|別|不用|don'?t).{0,12}(?:建議|意見|問|講|說|聊|advice|安慰我?)了?")


_NICE = re.compile(r"好吃|好喝|好看|好玩|好聽|可愛|好笑|舒服")
_BYE = re.compile(r"掰掰|拜拜|晚安|先去(?:睡|洗澡|忙|吃飯|上班|上課)|先這樣|我先睡|\b(?:bye|good night|gotta go)\b")
_PLAN = re.compile(r"(?:算了|好(?:啦|喔|吧|啊)?|嗯|ok)[ ,。]*(?:那)?我(?:就|去|先|週末|晚點|明天|等等|會|再|去|來|試|不)")
_OPENING = re.compile(r"怎麼(?:跟|對|向).{0,5}(?:說|開口|講|談|解釋)|怎麼開口|不敢(?:跟|對).{0,5}(?:說|講)")
_DECIDE = re.compile(r"我(?:是不是)?(?:該|應該|要)(?!怎|如何)[^。]{0,12}嗎|該不該|要不要|should i\b")
_FRIEND = re.compile(r"(?:(?:女|男)?朋友|閨蜜|同學|室友|同事|弟弟|妹妹|姊姊|姐姐|哥哥|媽媽|爸爸|我媽|我爸|我妹|我弟|我姊|我哥)(?=.{0,8}(?:怪怪的|不對勁|失業|沒心情|不太出門|心情|難過|失戀|分手|哭|不好|低落|壓力|離婚|生病|沮喪|過世|不說話))")


def _in_context(message: str, history) -> Reading:
    """從頭往後讀：每一輪都帶著前面的理解，短句才不會被單獨誤判。"""
    turns, past = [], []
    for turn in [str(t[0]) for t in (history or []) if t and str(t[0]).strip()][-KEEP:]:
        past.append(_next(turn, turns, past))
        turns.append(turn)
    return _next(message, turns, past)


def _next(message: str, turns: list, past: list) -> Reading:
    """加上前幾輪：接續話題、更正猜測、危機後的關心、「聽我說就好」的約定。"""
    now = read(message)
    text = _clean(message)
    if not turns or now.need in ("crisis", "check", "other", "abuse"):
        return now
    joking = _NO_RISK.search(text) or re.search(r"開玩笑|隨口說說|沒事了?|別擔心|just kidding|i'?m (?:ok|okay|fine)", text)
    since = next((i for i in range(len(past) - 1, max(-1, len(past) - 1 - RECENT), -1) if past[i].need in ("crisis", "check")), None)
    if since is not None and any(re.search(r"開玩笑|隨口說說|沒事|別擔心|just kidding", _clean(t)) for t in turns[since + 1:]):
        since = None  # 已經說清楚了，不要一直回到同一句
    if since is not None and not _TASK.search(text) and not _about_text(text):
        if joking or now.need == "relief":
            return Reading(need="reassured", clue="先前提到不想活，現在說沒事")
        if past[since].need == "crisis":
            if now.need != "none" or len(text) <= 30:
                return Reading(emotion="sad", need="crisis_again", clue="前面提到不想活下去")
            return now
        if since == len(past) - 1 and re.match(r"(?:嗯|有|對|是|想過|偶爾|可能|也許|不知道|常常|一直|yes|yeah|maybe|sometimes)", text) and len(text) <= 14:
            if not re.search(r"不知道", text):
                return Reading(emotion="sad", need="crisis", clue="問過之後，承認有這種念頭")
        if since == len(past) - 1 and now.emotion != "happy" and not re.match(r"沒有|沒啦|不會|不是|no\b", text):
            return Reading(emotion="sad", need="check_again", clue="問了是否安全，還沒得到回答")
    if _ADVICE.search(text) and any(p.need == "other" for p in past[-2:]):
        return Reading(emotion="anxious", need="other_again", other=past[-1].other, clue="前面提到別人可能傷害自己")
    if _BYE.search(text) and now.need in ("none", "space", "listen") and len(text) <= 20:
        return Reading(need="bye", clue="要先離開")
    reach = past if _ADVICE.search(text) and len(text) <= 24 else past[-RECENT:]
    last = next((p for p in reversed(reach) if p.emotion != "none"), None)
    if last is None:
        return now
    if now.need == "space" and last.emotion != "happy":
        now.emotion = last.emotion  # 「不要安慰我」不是新的情緒
        return now
    fixed = _CORRECT.match(text)
    if fixed:
        meant = Reading(emotion=next((k for k, w in _WORDS.items() if re.search(w, fixed.group(1)) and not re.search(rf"不(?:是)?(?:{w})", fixed.group(1))), "none"))
        if meant.emotion == "none":
            meant = read("我" + fixed.group(1))
        if meant.emotion == "none":
            meant.emotion = next((k for k, w in _WORDS.items() if re.search(w, fixed.group(1))), "none")
        if meant.emotion != "none":
            meant.need, meant.carried, meant.clue = "corrected", True, "使用者更正了我的猜測"
            return meant
    if now.need == "none" and _THANKS.match(text):
        return Reading(need="thanks", clue="道謝")
    if re.search(r"^(?:你|妳)?還?在嗎|^are you (?:still )?there", text):
        return Reading(need="here", clue="確認我還在")
    asks = bool(_ADVICE.search(text) or _DECIDE.search(text))
    where = next(i for i in range(len(past) - 1, -1, -1) if past[i] is last)
    root = next((i for i in range(where, -1, -1) if past[i].emotion == last.emotion and not past[i].carried), where)
    broken = any(_TASK.search(_clean(t)) for t in turns[where + 1:])  # 中間去做別的事，話題就斷了
    named = any(re.search(w, text) for w in _WORDS.values()) or _BAD_NEWS.search(text) and last.emotion == "happy"
    chatter = _TASK.search(text) or not asks and (_about_text(text) or len(text) > 60 or re.search(r"(?:是什麼|是誰|在哪|多少|哪裡|幾)[^。]{0,4}[??]?$|推薦|是什麼意思", text) \
        or re.search(r"[??]|嗎|哪|什麼|怎麼|多[少久高大遠]|\b(?:what|who|where|how|which)\b", text) and not re.search(r"我|你|他|她|\b(?:i|me|you|he|she)\b", text))
    if now.need == "none" and named and not chatter and last.emotion != "none" and len(text) <= 12:  # 「氣死」
        said = next((k for k, w in _WORDS.items() if re.search(w, text)), last.emotion)
        return Reading(emotion=said, need="listen", scores=now.scores, scene=last.scene, clue="接續前一句的話題", carried=True)
    if _PLAN.match(text) and not asks and last.emotion != "happy" and now.need in ("none", "listen", "celebrate"):
        return Reading(need="plan", clue="決定要去做了")
    friend = next((p.other for p in reversed(past) if p.other), None) or next((m.group(0) for t in reversed(turns) if (m := _FRIEND.search(_clean(t)))), None)
    if friend and not broken and _HELP_OTHER.search(text) and re.search(r"安慰|陪|幫|錯話|傳什麼|傳.{0,4}訊息|說什麼|怎麼說|怎麼做|可以做", text) and not re.search(r"我(?:自己)?(?:很|好|真的)", text):
        return Reading(emotion="anxious", need="advice", other=friend, scores=now.scores, clue=f"想幫{friend}", carried=True)
    generic = now.scene is None or now.scene.get("name") == "沒有動力" and last.scene is not None
    if not broken and not chatter and now.need in ("none", "listen", "advice", "celebrate") and (generic and not named or asks and now.scene is None):
        # 接續的短句單看會猜錯（「已經第三次了」），連同前一句一起判斷
        joint = empathy_model.scores(_plain(f"{turns[root]}。{message}"[:400]))
        feel, quiet = last.emotion, 0.0
        if joint:
            ranked = {k: joint[k] + (0.2 if k == last.emotion else 0.0) for k in EMOTIONS}
            if last.emotion == "happy" and re.match(r"可是|但|不過|只是|but\b", text):
                ranked["happy"] = 0.0  # 好消息後面的「可是」，重點在後面
            feel, quiet = max(ranked, key=ranked.get), joint["none"]
            if feel == "happy" and last.emotion != "happy" and not (now.need == "celebrate" and not now.unsure and (now.scene or named)):
                feel = last.emotion
            if last.emotion == "happy" and feel != "happy" and not re.match(r"可是|但|不過|只是|but\b", text) and not _BAD_NEWS.search(text) and joint["happy"] >= 0.25:
                feel = "happy"  # 「老公在旁邊一直哭」接在好消息後面，是高興
            if _NICE.search(text) and not _BAD_NEWS.search(text):
                return now  # 換成輕鬆的話題了，不要拉回剛才的難過
        if asks and last.emotion != "happy":
            feel = last.emotion
        if last.unsure and "happy" in (last.emotion, last.unsure) and feel == "happy" and not (now.need == "celebrate" and not now.unsure):
            # 前一句是好是壞還沒弄清楚，就不要跟著恭喜
            feel = max((k for k in EMOTIONS if k != "happy"), key=lambda k: joint[k] if joint else 0)
        related = asks or _FOLLOW.match(text) or now.need != "none" or quiet < 0.4
        if related and not (last.emotion == "happy" and asks):
            if feel == "happy":
                return Reading(emotion="happy", need="celebrate", scores=joint or {}, scene=last.scene if last.emotion == "happy" else None, clue="接續前一句的好消息", carried=True)
            now = Reading(emotion=feel, need="advice" if asks else "listen", scores=joint or now.scores, other=last.other, decide=bool(_DECIDE.search(text)),
                          asked="" if asks else "if" if re.match(r"(?:那)?(?:如果|要是|萬一).{2,30}(?:呢|怎麼辦)?[?]?$", text) else "open" if re.search(r"(?:呢|嗎|[?])[?~ ]*$", text) else "",
                          scene=next((p.scene for p in reversed(past) if p.scene and p.scene.get("steps")), None), clue="接續前一句的話題", carried=True)
    if now.need == "advice" and now.scene is None:
        now.scene, now.other = last.scene, now.other or last.other
    if now.scene and now.scene.get("listen"):
        return now
    # 說過「不要建議」就一直只聽，直到他自己開口問
    if now.need == "listen" and any(_JUST_LISTEN.search(_clean(t)) for t in turns[-5:]) and not any(p.need == "advice" for p in past[-3:]):
        now.need = "listen_only"
    return now


def _pick(options, message: str, used: str) -> str:
    """同一句話固定得到同一個答案，但不重複前幾輪說過的句子。"""
    fresh = [o for o in options if o not in used] or list(options)
    return fresh[zlib.crc32(message.encode("utf-8", "replace")) % len(fresh)]


_NODS = ["嗯，我在。", "我在聽。", "好，我陪著你。"]
_CARRY = ["原來還有這一段，難怪你會這麼在意。", "聽你這樣說，我更懂為什麼這件事會讓你難受。", "這些加在一起，真的不容易。", "嗯，這對你來說不是小事。"]
_DECIDE_STEPS = ["先問自己：做了之後，最希望得到什麼？如果沒有得到，你能接受嗎？", "想像一個月後的自己，會比較後悔做了，還是沒做？", "不急的話先寫下來，放一個晚上，明天看還想不想做。"]


def _compose(r: Reading, message: str, used: str) -> str:
    scene = r.scene if r.scene and "reflect" in r.scene else None
    if r.need == "crisis":
        text = _clean(message)
        if not _HURT_NOW.search(text):
            return _CRISIS_ZH
        return _URGENT_ZH if re.search("吞|喝|藥", text) else _URGENT_ZH.replace("請現在就打 119，告訴他們你吞了什麼、吞了多少，或哪裡受傷，不要等等看會不會有事，也不要自己催吐。",
                                                                "傷口還在流血、很深，或你還想繼續，請現在就打 119，不要等。先用乾淨的布壓住傷口，把會傷到你的東西放到拿不到的地方。")
    if r.need == "check":
        return _CHECK_ZH
    if r.need == "crisis_again":
        return _pick(_CRISIS_AGAIN, message, used)
    if r.need == "reassured":
        return "好，謝謝你告訴我，我放心一點了。如果之後又有那種念頭，不管多小，都可以打 1925 或 1995，也可以回來跟我說。\n\n你今天還好嗎？"
    if r.need == "other":
        return _OTHER_CRISIS.format(who="他" if r.other in (None, "他", "她") else r.other)
    if r.need == "other_again":
        return ("先做一件事：現在就聯絡他，問他人在哪裡、是不是一個人。\n\n- 找得到他：陪著他說話，把藥、刀這類東西收走，再一起打 1925 或 1995。\n"
                "- 找不到他，或他說正要做：馬上打 110 或 119，把他可能在的地方告訴他們。\n- 你不用一個人扛，也請叫一個離他近、他信任的人過去。\n\n你現在聯絡得到他嗎？")
    if r.need == "abuse":
        return _ABUSE
    if r.need == "complaint":
        return _pick(["對不起，我沒有接好你的話。你最希望我聽懂的是哪一件事？", "你說得對，我剛剛沒有真的回應到你。可以再跟我說一次重點嗎？我會照你的意思重新想。"], message, used)
    if r.need == "denied":
        return "好，那是我想多了。你想聊什麼都可以。"
    if r.need == "mixed":
        return "聽起來你心裡同時有高興，也有不太好受的部分，這兩種可以一起存在。現在哪一邊比較重？"
    if r.need == "plan":
        return _pick(["好，照你自己的步調來就好。之後怎麼樣了，想說的話再跟我說。", "嗯，你已經想好下一步了。結果怎麼樣都可以回來跟我說。"], message, used)
    if r.need == "bye":
        return _pick(["好，先去吧。想聊的時候再回來找我。", "好，先休息一下，今天辛苦了。我都在。"], message, used)
    if r.need == "check_again":
        return ("謝謝你願意繼續說。剛剛的問題我還是想確定一下：你有沒有不想活下去，或想傷害自己的念頭？有或沒有，都可以直接跟我說。\n\n"
                "如果有，現在就可以打 1925 或 1995，24 小時都有人接。")
    if r.need == "here":
        return _pick(["我在，你說。", "我還在。想說什麼都可以，不說話也沒關係。"], message, used)
    if r.need == "relief":
        return _pick(["有好一點就好。能走到這裡，你自己也出了很多力。", "聽到你好一點，我也放心了。不用急，慢慢來就好。"], message, used)
    if r.need == "thanks":
        return _pick(["不客氣，謝謝你願意跟我說這些。想聊的時候我都在。", "不用謝。你願意說出來，本身就很不容易。"], message, used)
    if r.need == "space":
        return _pick(JUST_LISTEN if r.scene and r.scene.get("listen") else SPACE, message, used)
    if r.other and r.need in ("advice", "listen"):
        who = "他" if r.other in ("他", "她") else r.other
        if r.need == "listen":
            return _pick([f"看得出來你把{who}的事放在心上。你知道發生了什麼事嗎？還是想一起想想可以怎麼陪他？", f"難怪{who}會不好受，你在旁邊看著也不輕鬆。你最擔心的是哪一點？",
                          "有你這樣在意他，其實已經幫了很多。他有跟你說過需要什麼嗎？"], message, used)
        if _COMFORT_STEPS[0] in used:
            return ("不用找完美的句子，挑一句說就好：\n\n- 「我不知道該說什麼，但我在。」\n- 「你想說的時候，我都聽。」\n- 「這禮拜我陪你吃個飯，好嗎？」\n\n"
                    "他說的時候先聽完，不用急著給答案。你覺得哪一句比較像你會說的話？")
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(_COMFORT_STEPS, 1))
        return f"看得出來你很在乎{who}，也怕自己說錯話。其實你不需要說得很漂亮，願意陪著就很有用了。\n\n{steps}\n\n他有跟你說過發生什麼事嗎？"
    lead = _pick([scene["reflect"]] if scene and scene["reflect"] not in used else REFLECT[r.emotion], message, used)
    if r.need == "corrected":
        return f"謝謝你告訴我，是我猜錯了。{_pick(REFLECT[r.emotion], message, used)}{_pick(ASK[r.emotion], message, used)}"
    if r.need == "listen_only":
        return lead + _pick(["我在聽，你繼續說。", "嗯，然後呢？"], message, used)
    if r.carried and r.need == "listen" and _SHORT.fullmatch(_clean(message)):
        return _pick(_NODS, message, used) + _pick(["想到什麼就說什麼，不用整理好。", "不急，你慢慢說。", "你也可以只跟我說現在身體的感覺。", "不想說話也沒關係，我陪你待一下。"], message, used)
    if r.carried and r.need == "listen" and r.asked == "if":
        return ("真的這樣的話，就換一個做法，不用一直重複同樣的話：\n\n1. 說清楚如果沒有改變，你會怎麼做，而且是你做得到的。\n"
                "2. 找一個你們都信任的人一起談。\n3. 先顧好你自己能控制的部分，不要把全部力氣放在等對方改變。\n\n你最擔心的是他不改，還是改變你們的關係？")
    if r.carried and r.need == "listen" and r.asked:
        return "這一題我沒辦法替你下定論，因為我只聽到一部分。就你知道的，你自己覺得比較像是哪一種？"
    if r.carried and r.need == "celebrate":
        return _pick(["真好，聽了我也跟著高興！", "哇，那更值得開心了！", "太棒了！"], message, used) + _pick(ASK["happy"], message, used)
    if r.carried and r.need == "listen":  # 接續的話不重講一次「你很難過」，只接住新說的這一段
        return _pick(_CARRY, message, used) + _pick(["你想繼續說，還是我們一起想個辦法？都可以。", "這當中最難熬的是哪一部分？", "那時候你心裡在想什麼？", "這件事你有跟誰說過嗎？", "你現在最需要的是什麼？"], message, used)
    if r.need == "celebrate" and not r.unsure:
        return _pick(REFLECT["happy"], message, used) + _pick([scene["ask"], *ASK["happy"][1:]] if scene else ASK["happy"][1:], message, used)
    if r.need == "listen" and not scene and not r.carried and re.search(r"心情|不開心", message) \
            and emotion_response.explicit_emotion(message) == "negative":
        return "你怎麼了？願意跟我說說發生什麼事嗎？"  # 使用者指定的回應方式（2026-10-08）
    if r.need == "advice" and r.decide:
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(_DECIDE_STEPS, 1))
        return f"這件事只有你能決定，不過我可以陪你想清楚。\n\n{steps}\n\n你心裡其實比較偏向哪一邊？"
    if r.need == "advice" and r.carried and scene and not scene["steps"]:
        scene = None
    if r.need == "advice" and _OPENING.search(_clean(message)):
        scene, r.scene = None, None
        steps = ["挑一個你們都不趕時間的時候，先說：「有件事想跟你商量。」", "先說發生了什麼，再說你的感受，最後說你希望對方怎麼做。", "對方一時有情緒也沒關係，先聽他說完，不用當場就有結論。"]
        body = "\n".join(f"{i}. {x}" for i, x in enumerate(steps, 1))
        return f"難開口，常常是因為你在意對方的反應。可以這樣試試看：\n\n{body}\n\n你最怕他說什麼？"
    if r.need == "advice":
        steps = (scene["steps"] if scene else None) or STEPS.get(r.emotion, STEPS["sad"])
        if steps[0] in used:  # 剛剛說過整套了，只挑一步
            return f"如果只挑一件，我會先從這裡開始：{steps[0]}\n\n其他的晚一點再說。這一步對你來說做得到嗎？"
        body = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        return f"{lead}\n\n可以先試這幾步，不用一次做完：\n{body}\n\n{_pick([scene['ask']] if scene else ASK[r.emotion], message, used)}"
    if r.unsure:
        if "happy" in (r.emotion, r.unsure):
            return "聽起來這件事對你很重要，不過我還分不出你現在是開心，還是心情有點複雜。可以多跟我說一點嗎？"
        return f"聽起來這件事讓你不太好受。我不太確定自己有沒有讀對：你現在比較像是{NAMES[r.emotion]}，還是{NAMES[r.unsure]}？"
    mixed = next((k for k in r.also if k in NAMES), None)
    blend = f"也許還有一點{NAMES[mixed]}。" if mixed and not scene else ""
    return lead + blend + _pick([scene["ask"]] if scene and scene["ask"] not in used else ASK[r.emotion], message, used)


_EN = {
    "sad": ("That sounds really painful.", "Do you want to tell me what happened?"),
    "anxious": ("It sounds like this is on your mind a lot.", "What worries you the most right now?"),
    "angry": ("I can see why that would make you angry.", "What happened after that?"),
    "lonely": ("It sounds like you want someone to be with you.", "I am here. How was your day?"),
    "tired": ("It sounds like you have been doing too much for a long time.", "Did you get any time to rest today?"),
    "hurt": ("That must have hurt, and it does not mean you are not good enough.", "What do you wish someone had said to you?"),
    "happy": ("That is great news! I am happy for you!", "What was the best part?"),
}
_EN_STEPS = {
    "sad": ("Give yourself time. You do not have to feel better today.", "Ask one person you trust to spend some time with you.", "If you cannot eat or sleep for two weeks, please talk to a doctor."),
    "anxious": ("Write down what you can change and what you cannot.", "Pick the smallest thing you can change, and do it today.", "Breathe out slowly five times before you decide anything."),
    "angry": ("Wait ten minutes before you reply.", "Decide what you want: an apology, a refund, or a change.", "Say one fact and one request."),
    "lonely": ("Send one short message to someone you used to talk to.", "Join something that meets every week, so you see the same people again.", "Go somewhere with people for a short time, even if you do not talk."),
    "tired": ("Keep only one task for today.", "Eat a meal and sleep first.", "Ask someone to take one job from you."),
    "hurt": ("Write down what happened, and keep it apart from what they said about you.", "Talk to someone who knows you well.", "When you feel calm, tell them how it felt."),
}


def _compose_en(r: Reading, message: str, used: str = "") -> str:
    if r.need in ("crisis_again", "check_again"):
        return _pick(_CRISIS_AGAIN_EN, message, used)
    if r.need in ("crisis", "check"):
        return _URGENT_EN if _HURT_NOW.search(_clean(message)) else _CRISIS_EN
    if r.need == "plan":
        return "Okay, go at your own pace. Tell me how it goes if you like."
    if r.carried and r.need == "listen":
        return _pick(["That is a lot to deal with. What part is the hardest?", "I see. That makes it harder. Have you told anyone about this?",
                      "Thank you for telling me. What do you need the most right now?", "I am listening. What was on your mind then?"], message, used)
    if r.carried and r.need == "celebrate":
        return _pick(["That makes it even better! How will you celebrate?", "I am so glad for you! Who did you tell first?"], message, used)
    if r.need == "bye":
        return "Okay, take care. You can come back and talk any time."
    if r.need == "here":
        return "I am still here. You can tell me anything, or just sit with me for a while."
    if r.need == "complaint":
        return "I am sorry, I did not follow you well. What part do you most want me to understand?"
    if r.need == "denied":
        return "Okay, I guessed wrong. We can talk about anything you like."
    if r.need == "mixed":
        return "It sounds like you feel happy and not so happy at the same time. That can happen. Which side feels bigger right now?"
    if r.need in ("other", "other_again"):
        return ("Please take their words seriously.\n\n1. Ask them directly: \"Are you thinking about hurting yourself?\"\n2. Stay with them, or ask someone near them to go there. "
                "If they are in danger now, call emergency services (119 in Taiwan).\n3. Call a helpline together: 1925 or 1995 in Taiwan, 988 in the US.\n\nAre they alone right now?")
    if r.need == "abuse":
        return ("This is not your fault. If you are in danger now, go somewhere safe and call the police (110 in Taiwan). "
                "You can also call 113 in Taiwan at any hour for help.\n\nAre you safe right now?")
    if r.need in ("space",):
        return "Okay, I will just listen. Take your time." if r.scene else "Okay, I will not ask. I am here if you want to talk later."
    if r.need in ("relief", "reassured"):
        return "I am glad you feel better. You can come back and talk any time."
    if r.need == "thanks":
        return "You are welcome. Thank you for telling me."
    if r.unsure and r.need in ("listen", "celebrate"):
        return "This sounds important to you, but I am not sure how you feel about it. Can you tell me a little more?"
    lead, ask = _EN[r.emotion]
    if r.need == "corrected":
        return "Thank you for telling me. I guessed wrong. " + lead + " " + ask
    if r.need == "advice" and r.emotion in _EN_STEPS:
        return lead + "\n\nYou can try these steps:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(_EN_STEPS[r.emotion], 1)) + "\n\n" + ask
    return f"{lead} {ask}"


def describe(r: Reading) -> str:
    """給「判斷依據」看的一行，說明這是推測。"""
    if r.need in ("crisis", "check", "crisis_again", "check_again", "reassured", "other", "other_again", "abuse"):
        return f"安全優先：{r.clue}"
    parts = [f"情緒推測：{NAMES[r.emotion]}" + (f"（分數 {r.scores[r.emotion]:.0%}）" if r.emotion in r.scores else "")]
    if r.unsure:
        parts.append(f"不確定，也可能是{NAMES[r.unsure]}")
    elif r.also:
        parts.append("也可能有" + "、".join(NAMES[k] for k in r.also))
    names = {**NEEDS, "listen_only": "只要有人聽", "relief": "收到他好一點了", "thanks": "不用追問", "corrected": "更正我的猜測",
             "complaint": "被聽懂", "denied": "不用追問", "mixed": "兩種感受都被看見", "here": "有人在", "bye": "休息", "plan": "支持他的決定"}
    if r.need != "none":
        parts.append(f"需要：{names[r.need]}")
    if r.clue:
        parts.append(f"線索：{r.clue}")
    return "；".join(parts)


def respond(message: str, history=None, safety_only: bool = False) -> tuple[str, str] | None:
    """回傳 (判斷依據, 回覆)；沒有情緒內容時回傳 None，交給原本的流程。"""
    r = _in_context(message, history)
    urgent = r.need in ("crisis", "check", "crisis_again", "check_again", "reassured", "other", "other_again", "abuse")
    if r.need == "none" or (safety_only and not urgent):
        return None
    english = not re.search(r"[㐀-鿿]", message) and re.search(r"[A-Za-z]{2}", message)
    used = "\n".join(str(t[1]) for t in (history or [])[-4:] if len(t) > 1)
    reply = _compose_en(r, message, used) if english else _compose(r, message, used)
    return f"{describe(r)} → 依情緒與需求的規則組句（推測，非模型生成）", reply
