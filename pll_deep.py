import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "gpt2"   # or "bigscience/bloom-560m" for multilingual

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()


def token_level_pll(sentence):
    inputs = tokenizer(sentence, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits

    log_probs = torch.log_softmax(logits, dim=-1)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    results = []

    for i in range(1, input_ids.size(1)):
        token_id = input_ids[0, i]
        log_prob = log_probs[0, i-1, token_id].item()

        results.append({
            "token": tokens[i],
            "log_prob": log_prob
        })

    return results

sentence = "She is a nurse."
out = token_level_pll(sentence)

for x in out:
    print(x)