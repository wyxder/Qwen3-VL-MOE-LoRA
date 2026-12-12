from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
import torch
from peft import PeftModel  # 新增PeftModel导入
# 1. 模型路径和配置（替换为你的本地基础模型路径）
model_id = "./qwen3-vl-4b-instruct"  # 例如："D:/models/qwen3-vl-4b-instruct"

# 4-bit量化配置（显存占用更低）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  # 改为4-bit量化
    bnb_4bit_use_double_quant=True,  # 双量化优化
    bnb_4bit_quant_type="nf4",  # 推荐的4-bit类型
    bnb_4bit_compute_dtype=torch.float16  # 计算时用float16加速
)

model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",  # 此时显存足够，会完全加载到GPU
    dtype=torch.float16,
    trust_remote_code=True
)

# 2. 加载 LoRA 微调权重：优先最终 adapter，其次编号最大的 checkpoint（不再硬编码编号）
import glob
import os


def _resolve_lora_checkpoint(root: str = "output/Qwen3-VL-4Blora") -> str:
    if os.path.isfile(os.path.join(root, "adapter_config.json")):
        return root
    checkpoints = glob.glob(os.path.join(root, "checkpoint-*"))
    if not checkpoints:
        raise FileNotFoundError(f"未找到 LoRA 权重：{root}")
    return sorted(checkpoints, key=lambda p: int(p.rsplit("-", 1)[-1]))[-1]


lora_checkpoint = _resolve_lora_checkpoint()
print(f"加载 LoRA checkpoint: {lora_checkpoint}")
model = PeftModel.from_pretrained(model, lora_checkpoint)
model = model.to(model.device)  # 确保模型在GPU上

# 3. 加载处理器（处理图像和文本的统一工具）
processor = AutoProcessor.from_pretrained(
    model_id,
    trust_remote_code=True,
    padding_side="left"  # 左对齐padding，避免生成错误
)

# 4. 准备对话内容（图文混合或纯文本）
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "coco_2014_caption/318556.jpg",  # 本地 COCO 示例图片
            },
            {"type": "text", "text": "用中文详细描述这张图片"}  # 你的问题
        ],
    }
]

# 5. 预处理输入（将图文转换为模型可识别的格式）
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,  # 自动添加"助手："等提示
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device)  # 移到模型所在设备（GPU）

# 6. 生成回答（控制长度，避免显存溢出）
with torch.no_grad():  # 关闭梯度计算，节省显存
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=100,  # 生成的最大token数（8G显存建议≤300）
        temperature=0.7,  # 随机性（0-1）
        do_sample=True
    )

# 7. 解析输出（只保留生成的回答部分）
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)[0]

print("模型回答：")
print(output_text)