"""
Offline LLM Visual Description Generator (ADK / CuPL-style) for ARL Multi-Prompt Anchors.
Generates a JSON file at `my_impl/llm_prompts/<dataset>.json` mapping each class name
to M visually descriptive sentences.

Supports:
  1. --provider hf (open-weight local HuggingFace LLM, default Qwen/Qwen2.5-32B-Instruct, 4-bit / GPU+CPU auto offload)
  2. --provider gemini (uses GEMINI_API_KEY + google-genai)
  3. --provider openai (uses OPENAI_API_KEY + openai)
  4. --provider template (offline zero-API multi-perspective descriptive template bank)
"""
import argparse
import json
import os
import re


DOMAIN_PERSPECTIVE_TEMPLATES = {
    "fgvc": [
        "a photo of a {} aircraft showing its fuselage shape and wing configuration.",
        "a side-view photograph of a {} airplane on a runway or in flight.",
        "a close-up photo of a {} plane highlighting its tail fin and engine placement.",
        "an aviation photograph of a {}, a distinct commercial or military aircraft model.",
        "a clear outdoor photo of a {} aircraft with characteristic nose and landing gear.",
    ],
    "dtd": [
        "a close-up photograph of a {} surface texture pattern.",
        "a detailed macro photo showing {} material and visual grain.",
        "a repeating {} texture pattern with characteristic surface geometry.",
        "an image of a {} textured object showing fine surface structure.",
        "a studio photo highlighting the {} texture and shading.",
    ],
    "eurosat": [
        "a top-down satellite image showing {} land cover.",
        "an aerial remote sensing photo of {} terrain from above.",
        "a Sentinel-2 multispectral satellite patch depicting {} landscape.",
        "an overhead earth observation image of {} structures and ground texture.",
        "a nadir-view satellite photograph of a {} region.",
    ],
    "oxford_flowers": [
        "a close-up botanical photo of a {} flower showing petal shape and color.",
        "a natural photograph of a blooming {} blossom with distinct stamens and leaves.",
        "a macro image of a {} flower highlighting its petal arrangement.",
        "a garden photograph of a {} plant in full bloom.",
        "a detailed photo of a {}, a species of flowering plant.",
    ],
    "food101": [
        "a close-up food photograph of {} served on a plate.",
        "a dish of {} showing its characteristic ingredients, color, and texture.",
        "a restaurant photo of freshly prepared {} food.",
        "an overhead photograph of {} meal with typical garnish and plating.",
        "a detailed culinary photo of {}, a type of food.",
    ],
    "oxford_pets": [
        "a photo of a {}, a breed of pet with distinctive coat color and markings.",
        "a portrait photograph of a {} showing its facial structure and ears.",
        "a full-body photo of a {} pet highlighting its fur texture and build.",
        "a natural outdoor photo of a {} animal.",
        "a clear photograph of a {}, a domestic cat or dog breed.",
    ],
    "ham10000": [
        "a dermatoscopic image of {} skin lesion showing characteristic pigmentation.",
        "a clinical dermoscopy photograph of {} with typical border and vascular pattern.",
        "a magnified dermatological photo showing {} lesion morphology.",
        "a medical dermoscopy scan of a {} cutaneous lesion.",
        "a high-resolution dermatoscopic view of {} on human skin.",
    ],
    "bloodmnist": [
        "a microscopic hematology smear photo of a {} blood cell.",
        "a stained peripheral blood microscopy image showing {} nucleus and cytoplasm morphology.",
        "a high-magnification clinical slide of a {} leukocyte or platelet.",
        "a pathology microscope image depicting {} cellular granules and shape.",
        "a laboratory blood cell photograph of a {}.",
    ],
    "pathmnist": [
        "an H&E stained colorectal histopathology patch showing {}.",
        "a microscopic pathology tissue section depicting {} cellular architecture.",
        "a digital histopathology slide image of {} in colon tissue.",
        "a stained histological photograph highlighting {} tissue morphology.",
        "a clinical pathology patch showing characteristic {} structure.",
    ],
    "default": [
        "a photo of a {} showing its distinctive visual appearance.",
        "a clear photograph of a {} highlighting its shape, color, and texture.",
        "a close-up image of a {} in a natural setting.",
        "a detailed view of a {} showing key identifying features.",
        "an example photograph of a {}.",
    ],
}


ADK_PROMPT_TEMPLATE = (
    "You are generating Auxiliary Descriptive Knowledge (ADK) visual descriptions for CLIP few-shot classification.\n"
    "Target category: '{cls}' in the '{ds}' dataset.\n"
    "Generate exactly {m} concise, distinct, single-sentence visual descriptions (each 10-22 words) that describe "
    "directly observable visual cues of '{cls}' covering diverse facets:\n"
    "  1) overall shape, silhouette, or structural geometry;\n"
    "  2) characteristic colors, markings, staining, or surface texture;\n"
    "  3) discriminative parts or fine-grained local features;\n"
    "  4) typical viewpoint, scale, or visual context/background;\n"
    "  5) key visual traits that distinguish '{cls}' from visually similar classes.\n"
    "Every sentence must naturally mention '{cls}' and contain only observable visual appearance (no abstract trivia). "
    "Return ONLY a valid JSON array of {m} strings with no markdown or extra text."
)


def _parse_json_list(text, expected_m, fallback_cls):
    text = text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            arr = json.loads(text[start:end + 1])
            if isinstance(arr, list):
                cleaned = [str(x).strip() for x in arr if str(x).strip()]
                if cleaned:
                    return cleaned[:expected_m]
        except Exception:
            pass
    # Fallback: extract quoted lines or numbered lines
    lines = [re.sub(r"^\s*(?:\d+[\.\)]\s*|-\s*)", "", l).strip().strip('",') for l in text.splitlines()]
    lines = [l for l in lines if len(l) >= 12 and not l.startswith("[") and not l.startswith("]")]
    if lines:
        return lines[:expected_m]
    return [f"a photo of a {fallback_cls} showing its distinctive visual appearance."]


def generate_via_hf(dataset_name, classnames, model_name, num_prompts, out_path=None, load_in_4bit=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = model_name or "Qwen/Qwen2.5-32B-Instruct"
    print(f"[HF] Loading open-weight model: {model_id} (4-bit={load_in_4bit})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    kwargs = {"device_map": "auto", "low_cpu_mem_usage": True}
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )
        except Exception as e:
            print(f"[HF] 4-bit unavailable ({e}), falling back to bfloat16/float16 device_map=auto", flush=True)
            kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()

    out = {}
    if out_path and os.path.exists(out_path):
        try:
            with open(out_path, "r") as f:
                out = json.load(f)
            print(f"[HF] Resuming from {out_path} ({len(out)}/{len(classnames)} classes already generated)", flush=True)
        except Exception:
            out = {}

    for idx, c in enumerate(classnames, 1):
        if c in out and isinstance(out[c], list) and len(out[c]) >= num_prompts:
            continue
        clean = c.replace("_", " ")
        messages = [
            {"role": "system", "content": "You are an expert computer vision dataset annotator. Output strictly valid JSON arrays."},
            {"role": "user", "content": ADK_PROMPT_TEMPLATE.format(m=num_prompts, cls=clean, ds=dataset_name)},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.35,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = gen[0][inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        out[c] = _parse_json_list(decoded, num_prompts, clean)
        if idx % 5 == 0 or idx == len(classnames):
            print(f"[HF] {dataset_name}: {idx}/{len(classnames)} classes done (latest: {clean})", flush=True)
            if out_path:
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, "w") as f:
                    json.dump(out, f, indent=2)
    return out


def generate_via_llm(dataset_name, classnames, provider, model_name, num_prompts, out_path=None, load_in_4bit=True):
    if provider == "hf":
        return generate_via_hf(dataset_name, classnames, model_name, num_prompts, out_path=out_path, load_in_4bit=load_in_4bit)
    prompt_tpl = ADK_PROMPT_TEMPLATE
    out = {}
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        for c in classnames:
            clean = c.replace("_", " ")
            resp = client.chat.completions.create(
                model=model_name or "gpt-4o-mini",
                messages=[{"role": "user", "content": prompt_tpl.format(m=num_prompts, cls=clean, ds=dataset_name)}],
                temperature=0.3,
            )
            text = resp.choices[0].message.content.strip()
            out[c] = _parse_json_list(text, num_prompts, clean)
    elif provider == "gemini":
        from google import genai
        client = genai.Client()
        for c in classnames:
            clean = c.replace("_", " ")
            resp = client.models.generate_content(
                model=model_name or "gemini-2.5-flash",
                contents=prompt_tpl.format(m=num_prompts, cls=clean, ds=dataset_name),
            )
            text = resp.text.strip()
            out[c] = _parse_json_list(text, num_prompts, clean)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    return out


def generate_offline_templates(dataset_name, classnames):
    tpls = DOMAIN_PERSPECTIVE_TEMPLATES.get(dataset_name, DOMAIN_PERSPECTIVE_TEMPLATES["default"])
    return {c: [t.format(c.replace("_", " ")) for t in tpls] for c in classnames}


def main():
    parser = argparse.ArgumentParser(description="Generate offline LLM multi-prompt JSON for a dataset")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--root_path", type=str, default="")
    parser.add_argument("--classnames", type=str, nargs="*", default=None, help="Optional explicit classnames list")
    parser.add_argument("--provider", type=str, default="template", choices=["template", "hf", "openai", "gemini"])
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit quantization for --provider hf")
    parser.add_argument("--output_path", type=str, default=None)
    args = parser.parse_args()

    if args.classnames:
        classnames = args.classnames
    else:
        from datasets import build_dataset
        ds = build_dataset(args.dataset, args.root_path, 1, None)
        classnames = list(ds.classnames)

    out_path = args.output_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_prompts", f"{args.dataset}.json")
    if args.provider == "template":
        prompts_dict = generate_offline_templates(args.dataset, classnames)
    else:
        prompts_dict = generate_via_llm(
            args.dataset, classnames, args.provider, args.model, args.num_prompts,
            out_path=out_path, load_in_4bit=not args.no_4bit,
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(prompts_dict, f, indent=2)
    print(f"Saved {len(prompts_dict)} classes ({args.provider}) to {out_path}")


if __name__ == "__main__":
    main()
