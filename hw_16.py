import spacy
import pandas as pd
from spacy import displacy


def load_ukrainian_model(model_name="uk_core_news_sm"):
    try:
        nlp = spacy.load(model_name)
    except OSError:
        raise OSError(
            f"Модель не знайдена."
            )
    return nlp


def extract_entities(text, nlp):
    doc = nlp(text)
    entities = [(ent.text, ent.label_, ent.start_char, ent.end_char) for ent in doc.ents]
    return entities



def print_entities(text, nlp):
    doc = nlp(text)
    print(f"Текст: {text}\n")
    if not doc.ents:
        return
    for ent in doc.ents:
        print(f"{ent.text:<30} {ent.label_:<8} [{ent.start_char}:{ent.end_char}]")


def entities_to_dataframe(texts, nlp):
    rows = []
    for doc_id, text in enumerate(texts):
        doc = nlp(text)
        for ent in doc.ents:
            rows.append({
                "doc_id": doc_id,
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            })
    return pd.DataFrame(rows)


def render_entities_html(text, nlp, output_path="ner_visualization.html"):
    doc = nlp(text)
    html = displacy.render(doc, style="ent", jupyter=False)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path


if __name__ == '__main__':
    nlp = load_ukrainian_model('uk_core_news_sm')
    
    sample_texts = [
        "Президент Володимир Зеленський зустрівся з представниками "
        "Європейського Союзу у Брюсселі минулого тижня.",
 
        "Компанія Apple представила новий iPhone на конференції в Каліфорнії.",
 
        "Тарас Шевченко народився 9 березня 1814 року в селі Моринці "
        "на Черкащині.",
 
        "Київський національний університет імені Тараса Шевченка "
        "є одним із найстаріших вишів України.",
 
        "Збірна України з футболу зіграє проти Німеччини на стадіоні "
        "в Мюнхені у вересні.",
    ]

    for i, text in enumerate(sample_texts, 1):
        print_entities(text, nlp)

    df = entities_to_dataframe(sample_texts, nlp)
    print(df.to_string(index=False))

    html_path = render_entities_html(sample_texts[0], nlp)