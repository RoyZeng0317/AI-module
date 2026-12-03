from peft import LoraConfig, get_peft_model
import matplotlib
config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)

# 
model = get_peft_model(base_model, config)

model.print_trainable_parameters()  # 打印可訓練參數數量