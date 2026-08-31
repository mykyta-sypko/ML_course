from transformers import pipeline, T5Tokenizer, T5ForConditionalGeneration


def translate_with_t5(text, target_lang="German", model_name="t5-small"):
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    prompt = f'Translate English to {target_lang}: {text}'
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids

    outputs = model.generate(input_ids, max_new_tokens=128, num_beams=4)
    translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return translation


if __name__ == '__main__':
    english_text = 'I am learning Machine Learning course'

    translated = translate_with_t5(english_text)
    print(translated)
