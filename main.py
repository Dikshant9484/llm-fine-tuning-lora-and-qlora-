# =========================
# 1. Install dependencies
# =========================
# Run in terminal / Colab cell
%pip install unsloth transformers datasets trl accelerate bitsandbytes

# =========================
# 2. Imports
# =========================
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

# =========================
# 3. Configuration
# =========================
max_seq_length = 2048
dtype = None                 # auto-detect fp16 / bf16
load_in_4bit = True          # QLoRA switch

# =========================
# 4. Load model + tokenizer (4-bit NF4)
# =========================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "meta-llama/Llama-2-7b-hf",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# =========================
# 5. Add LoRA adapters
# ========= =================
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = 16,
    lora_dropout = 0.05,
    bias = "none",
    use_gradient_checkpointing = True,
    random_state = 42,
)

# =========================
# 6. Load dataset
# =========================
dataset = load_dataset("tatsu-lab/alpaca", split="train")

def format_prompt(example):
    return f"""### Instruction:
{example['instruction']}

### Input:
{example['input']}

### Response:
{example['output']}"""

dataset = dataset.map(lambda x: {
    "text": format_prompt(x)
})

# =========================
# 7. Tokenization
# =========================
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=max_seq_length,
    )

tokenized_dataset = dataset.map(tokenize, batched=True)

# =========================
# 8. Trainer setup
# =========================
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = tokenized_dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    args = TrainingArguments(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        warmup_steps = 100,
        max_steps = 1000,
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 10,
        optim = "paged_adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        output_dir = "outputs",
        save_steps = 200,
        report_to = "none",
    ),
)

# =========================
# 9. Train
# =========================
trainer.train()

# =========================
# 10. Save LoRA adapters
# =========================
model.save_pretrained("qlora-adapters")
tokenizer.save_pretrained("qlora-adapters")



#####OUTPUT#####
####ypu will get th see these lines< used google colab> provides gpu by connecting the runtime to T4 (tesla 4 ) gpu
Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/lib/python3.12/dist-packages (from jinja2->torch>=2.4.0->unsloth) (3.0.3)
🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.
🦥 Unsloth Zoo will now patch everything to make training faster!
==((====))==  Unsloth 2026.1.4: Fast Llama patching. Transformers: 4.57.6.
   \\   /|    Tesla T4. Num GPUs = 1. Max memory: 14.741 GB. Platform: Linux.
O^O/ \_/ \    Torch: 2.10.0+cu128. CUDA: 7.5. CUDA Toolkit: 12.8. Triton: 3.6.0
\        /    Bfloat16 = FALSE. FA [Xformers = 0.0.34. FA2 = False]
 "-____-"     Free license: http://github.com/unslothai/unsloth
Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!
Unsloth: Dropout = 0 is supported for fast patching. You are using dropout = 0.05.
Unsloth will patch all other layers, except LoRA matrices, causing a performance hit.
Unsloth 2026.1.4 patched 32 layers with 0 QKV layers, 0 O layers and 0 MLP layers.
Map: 100%
 52002/52002 [00:02<00:00, 20159.89 examples/s]
Map:   4%
 1000/52002 [00:00<00:50, 1010.10 examples/s]
