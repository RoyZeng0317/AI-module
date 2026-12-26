"""照片辨識第二個模型（Open Images 約 600 種）的標籤整理：對應到 COCO 的同一種東西、
哪些只是籠統的說法或零件，以及中文名稱。"""

from live_vision import LABELS

# 跟 COCO 是同一種東西：改用 COCO 的標籤，兩個模型都看到時才能合併
SAME_AS_COCO = {
    "Aircraft": "airplane", "Boy": "person", "Girl": "person", "Man": "person", "Woman": "person", "Person": "person",
    "Cattle": "cow", "Bull": "cow", "Brown bear": "bear", "Computer keyboard": "keyboard", "Computer monitor": "tv",
    "Television": "tv", "Computer mouse": "mouse", "Doughnut": "donut", "Flying disc": "frisbee", "Hair dryer": "hair drier",
    "Houseplant": "potted plant", "Kitchen & dining room table": "dining table", "Kitchen knife": "knife", "Loveseat": "couch",
    "Studio couch": "couch", "Sofa bed": "couch", "Microwave oven": "microwave", "Mobile phone": "cell phone",
    "Remote control": "remote", "Ski": "skis", "Mug": "cup", "Coffee cup": "cup", "Ball": "sports ball",
    "Football": "sports ball", "Volleyball (Ball)": "sports ball", "Tennis ball": "sports ball", "Clock": "clock",
    **{name.capitalize(): name for name in LABELS if name != "mouse"},      # Open Images 的 Mouse 是老鼠
}

# 零件：在某樣東西裡面時就不說（例如人身上的「臉」、汽車的「輪子」）
_PARTS = """
Auto part=汽車零件|Bicycle wheel=腳踏車輪|Clothing=衣物|Fashion accessory=配件|Footwear=鞋子|
Human arm=手臂|Human beard=鬍子|Human body=人體|Human ear=耳朵|Human eye=眼睛|Human face=人臉|
Human foot=腳|Human hair=頭髮|Human hand=手|Human head=頭|Human leg=腿|Human mouth=嘴巴|
Human nose=鼻子|Tire=輪胎|Vehicle registration plate=車牌|Wheel=輪子
"""

# 籠統的說法：同一個位置已經認出更明確的東西時就不說
_GENERIC = """
Animal=動物|Baked goods=烘焙食品|Bathroom accessory=衛浴用品|Carnivore=肉食動物|Container=容器|
Dairy Product=乳製品|Dessert=甜點|Drink=飲料|Fast food=速食|Food=食物|Fruit=水果|Furniture=家具|
Hiking equipment=登山用品|Home appliance=家電|Insect=昆蟲|Invertebrate=無脊椎動物|
Kitchen appliance=廚房電器|Kitchen utensil=廚房用具|Kitchenware=廚具|Land vehicle=車輛|
Luggage and bags=包包|Mammal=哺乳動物|Marine invertebrates=海洋無脊椎動物|Marine mammal=海洋哺乳動物|
Medical equipment=醫療用品|Musical instrument=樂器|Office supplies=文具|Personal care=個人護理用品|
Plant=植物|Plumbing fixture=衛浴設備|Reptile=爬蟲類|Seafood=海鮮|Shellfish=貝類|Snack=點心|
Sports equipment=運動用品|Tableware=餐具|Tool=工具|Toy=玩具|Vegetable=蔬菜|Vehicle=車輛|Watercraft=船隻|
Weapon=武器
"""

_THINGS = """
Accordion=手風琴|Adhesive tape=膠帶|Alarm clock=鬧鐘|Alpaca=羊駝|Ambulance=救護車|Ant=螞蟻|Antelope=羚羊|Armadillo=犰狳|
Artichoke=朝鮮薊|Axe=斧頭|Bagel=貝果|Balance beam=平衡木|Balloon=氣球|Band-aid=OK 繃|Banjo=班鳩琴|Barge=駁船|Barrel=木桶|
Bat (Animal)=蝙蝠|Bathroom cabinet=浴室櫃|Bathtub=浴缸|Beaker=燒杯|Bee=蜜蜂|Beehive=蜂窩|Beer=啤酒|Beetle=甲蟲|
Bell pepper=甜椒|Belt=皮帶|Bicycle helmet=自行車安全帽|Bidet=坐浴盆|Billboard=廣告看板|Billiard table=撞球桌|
Binoculars=雙筒望遠鏡|Blender=果汁機|Blue jay=藍松鴉|Bomb=炸彈|Bookcase=書櫃|Boot=靴子|Bottle opener=開瓶器|
Bow and arrow=弓箭|Bowling equipment=保齡球用品|Box=盒子|Brassiere=胸罩|Bread=麵包|Briefcase=公事包|Bronze sculpture=銅像|
Building=建築物|Burrito=墨西哥捲餅|Bust=半身像|Butterfly=蝴蝶|Cabbage=高麗菜|Cabinetry=櫃子|Cake stand=蛋糕架|
Calculator=計算機|Camel=駱駝|Camera=相機|Can opener=開罐器|Canary=金絲雀|Candle=蠟燭|Candy=糖果|Cannon=大砲|Canoe=獨木舟|
Cantaloupe=哈密瓜|Cart=推車|Cassette deck=卡式錄音機|Castle=城堡|Cat furniture=貓跳台|Caterpillar=毛毛蟲|Ceiling fan=吊扇|
Cello=大提琴|Centipede=蜈蚣|Chainsaw=鏈鋸|Cheese=起司|Cheetah=獵豹|Chest of drawers=抽屜櫃|Chicken=雞|Chime=風鈴|
Chisel=鑿子|Chopsticks=筷子|Christmas tree=聖誕樹|Closet=衣櫥|Coat=外套|Cocktail=調酒|Cocktail shaker=雪克杯|Coconut=椰子|
Coffee=咖啡|Coffee table=茶几|Coffeemaker=咖啡機|Coin=硬幣|Common fig=無花果|Common sunflower=向日葵|
Convenience store=便利商店|Cookie=餅乾|Cooking spray=噴霧油|Corded phone=有線電話|Cosmetics=化妝品|Countertop=流理台|
Cowboy hat=牛仔帽|Crab=螃蟹|Cream=乳霜|Cricket ball=板球|Crocodile=鱷魚|Croissant=可頌|Crown=皇冠|Crutch=拐杖|
Cucumber=小黃瓜|Cupboard=碗櫃|Curtain=窗簾|Cutting board=砧板|Dagger=匕首|Deer=鹿|Desk=書桌|Diaper=尿布|Dice=骰子|
Digital clock=電子鐘|Dinosaur=恐龍|Dishwasher=洗碗機|Dog bed=狗床|Doll=洋娃娃|Dolphin=海豚|Door=門|Door handle=門把|
Dragonfly=蜻蜓|Drawer=抽屜|Dress=洋裝|Drill (Tool)=電鑽|Drinking straw=吸管|Drum=鼓|Duck=鴨子|Dumbbell=啞鈴|Eagle=老鷹|
Earrings=耳環|Egg (Food)=蛋|Envelope=信封|Eraser=橡皮擦|Face powder=蜜粉|Facial tissue holder=面紙盒|Falcon=隼|Fax=傳真機|
Fedora=紳士帽|Filing cabinet=檔案櫃|Fireplace=壁爐|Fish=魚|Flag=旗子|Flashlight=手電筒|Flower=花|Flowerpot=花盆|Flute=長笛|
Food processor=食物調理機|Football helmet=美式足球頭盔|Fountain=噴水池|Fox=狐狸|French fries=薯條|French horn=法國號|
Frog=青蛙|Frying pan=平底鍋|Garden Asparagus=蘆筍|Gas stove=瓦斯爐|Glasses=眼鏡|Glove=手套|Goat=山羊|Goggles=護目鏡|
Goldfish=金魚|Golf ball=高爾夫球|Golf cart=高爾夫球車|Gondola=貢多拉船|Goose=鵝|Grape=葡萄|Grapefruit=葡萄柚|
Grinder=研磨機|Guacamole=酪梨醬|Guitar=吉他|Hair spray=定型噴霧|Hamburger=漢堡|Hammer=鐵鎚|Hamster=倉鼠|Hand dryer=烘手機|
Handgun=手槍|Harbor seal=海豹|Harmonica=口琴|Harp=豎琴|Harpsichord=大鍵琴|Hat=帽子|Headphones=耳機|Heater=暖氣機|
Hedgehog=刺蝟|Helicopter=直升機|Helmet=安全帽|High heels=高跟鞋|Hippopotamus=河馬|Honeycomb=蜂巢|Horizontal bar=單槓|
House=房子|Humidifier=加濕器|Ice cream=冰淇淋|Indoor rower=划船機|Infant bed=嬰兒床|Ipod=iPod|Isopod=等足蟲|Jacket=夾克|
Jacuzzi=按摩浴缸|Jaguar (Animal)=美洲豹|Jeans=牛仔褲|Jellyfish=水母|Jet ski=水上摩托車|Jug=水壺|Juice=果汁|Kangaroo=袋鼠|
Kettle=熱水壺|Koala=無尾熊|Ladder=梯子|Ladle=湯勺|Ladybug=瓢蟲|Lamp=燈|Lantern=燈籠|Lavender (Plant)=薰衣草|Lemon=檸檬|
Leopard=豹|Light bulb=燈泡|Light switch=電燈開關|Lighthouse=燈塔|Lily=百合|Limousine=加長型轎車|Lion=獅子|Lipstick=口紅|
Lizard=蜥蜴|Lobster=龍蝦|Lynx=山貓|Magpie=喜鵲|Mango=芒果|Maple=楓樹|Maracas=沙鈴|Measuring cup=量杯|Mechanical fan=電風扇|
Microphone=麥克風|Milk=牛奶|Miniskirt=迷你裙|Mirror=鏡子|Missile=飛彈|Mixer=攪拌機|Mixing bowl=攪拌盆|Monkey=猴子|
Moths and butterflies=蛾或蝴蝶|Mouse=老鼠|Muffin=瑪芬|Mule=騾子|Mushroom=蘑菇|Musical keyboard=電子琴|Nail (Construction)=釘子|
Necklace=項鍊|Nightstand=床頭櫃|Oboe=雙簧管|Office building=辦公大樓|Organ (Musical Instrument)=管風琴|Ostrich=鴕鳥|
Otter=水獺|Owl=貓頭鷹|Oyster=牡蠣|Paddle=船槳|Palm tree=棕櫚樹|Pancake=鬆餅|Panda=貓熊|Paper cutter=裁紙機|Paper towel=紙巾|
Parachute=降落傘|Parrot=鸚鵡|Pasta=義大利麵|Pastry=酥皮點心|Peach=桃子|Pear=西洋梨|Pen=筆|Pencil case=鉛筆盒|
Pencil sharpener=削鉛筆機|Penguin=企鵝|Perfume=香水|Personal flotation device=救生衣|Piano=鋼琴|Picnic basket=野餐籃|
Picture frame=相框|Pig=豬|Pillow=枕頭|Pineapple=鳳梨|Pitcher (Container)=水瓶|Pizza cutter=披薩刀|Plastic bag=塑膠袋|
Plate=盤子|Platter=大盤子|Polar bear=北極熊|Pomegranate=石榴|Popcorn=爆米花|Porch=門廊|Porcupine=豪豬|Poster=海報|
Potato=馬鈴薯|Power plugs and sockets=插頭或插座|Pressure cooker=壓力鍋|Pretzel=椒鹽捲餅|Printer=印表機|Pumpkin=南瓜|
Punching bag=沙包|Rabbit=兔子|Raccoon=浣熊|Racket=球拍|Radish=櫻桃蘿蔔|Ratchet (Device)=棘輪扳手|Raven=渡鴉|
Rays and skates=魟魚|Red panda=小貓熊|Rhinoceros=犀牛|Rifle=步槍|Ring binder=活頁夾|Rocket=火箭|Roller skates=溜冰鞋|Rose=玫瑰|
Rugby ball=橄欖球|Ruler=尺|Salad=沙拉|Salt and pepper shakers=胡椒鹽罐|Sandal=涼鞋|Saucer=碟子|Saxophone=薩克斯風|Scale=秤|
Scarf=圍巾|Scoreboard=記分板|Scorpion=蠍子|Screwdriver=螺絲起子|Sculpture=雕塑|Sea lion=海獅|Sea turtle=海龜|Seahorse=海馬|
Seat belt=安全帶|Segway=賽格威|Serving tray=托盤|Sewing machine=縫紉機|Shark=鯊魚|Shelf=架子|Shirt=襯衫|Shorts=短褲|
Shotgun=霰彈槍|Shower=蓮蓬頭|Shrimp=蝦子|Skirt=裙子|Skull=頭骨|Skunk=臭鼬|Skyscraper=摩天大樓|Slow cooker=慢燉鍋|Snail=蝸牛|
Snake=蛇|Snowman=雪人|Snowmobile=雪上摩托車|Snowplow=剷雪車|Soap dispenser=給皂機|Sock=襪子|Sombrero=墨西哥帽|Sparrow=麻雀|
Spatula=鍋鏟|Spice rack=香料架|Spider=蜘蛛|Sports uniform=球衣|Squash (Plant)=瓜類|Squid=魷魚|Squirrel=松鼠|Stairs=樓梯|
Stapler=釘書機|Starfish=海星|Stationary bicycle=健身車|Stethoscope=聽診器|Stool=凳子|Strawberry=草莓|Street light=路燈|
Stretcher=擔架|Submarine=潛水艇|Submarine sandwich=潛艇堡|Suit=西裝|Sun hat=遮陽帽|Sunglasses=太陽眼鏡|Sushi=壽司|Swan=天鵝|
Swim cap=泳帽|Swimming pool=游泳池|Swimwear=泳裝|Sword=劍|Syringe=針筒|Table=桌子|Table tennis racket=桌球拍|
Tablet computer=平板電腦|Taco=墨西哥夾餅|Tank=坦克|Tap=水龍頭|Tart=塔點|Taxi=計程車|Tea=茶|Teapot=茶壺|Telephone=電話|
Tent=帳篷|Tiara=頭冠|Tick=蜱蟲|Tiger=老虎|Tin can=罐頭|Toilet paper=衛生紙|Tomato=番茄|Torch=火炬|Tortoise=陸龜|Towel=毛巾|
Tower=塔|Traffic sign=交通標誌|Training bench=健身椅|Treadmill=跑步機|Tree=樹|Tree house=樹屋|Tripod=三腳架|Trombone=長號|
Trousers=長褲|Trumpet=小號|Turkey=火雞|Turtle=烏龜|Unicycle=獨輪車|Van=廂型車|Violin=小提琴|Waffle=格子鬆餅|
Waffle iron=鬆餅機|Wall clock=壁鐘|Wardrobe=衣櫃|Washing machine=洗衣機|Waste container=垃圾桶|Watch=手錶|Watermelon=西瓜|
Whale=鯨魚|Wheelchair=輪椅|Whisk=打蛋器|Whiteboard=白板|Willow=柳樹|Window=窗戶|Window blind=百葉窗|Wine=葡萄酒|
Wine rack=酒架|Winter melon=冬瓜|Wok=炒菜鍋|Wood-burning stove=柴爐|Woodpecker=啄木鳥|Worm=蟲|Wrench=扳手|Zucchini=櫛瓜
"""


def _table(text: str) -> dict[str, str]:
    return dict(pair.split("=") for pair in text.replace("\n", "").strip("|").split("|"))


PARTS = _table(_PARTS)
GENERIC = _table(_GENERIC)
NAMES = {**{label: zh for label, (zh, *_) in LABELS.items()}, **PARTS, **GENERIC, **_table(_THINGS)}
