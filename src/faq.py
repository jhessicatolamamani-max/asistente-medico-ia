from sentence_transformers import SentenceTransformer, util
import json

modelo = SentenceTransformer('all-MiniLM-L6-v2')

def cargar_faq(ruta="faq_salud.json"):
    with open(ruta, "r", encoding="utf-8") as f:
        base = json.load(f)
    preguntas = list(base.keys())
    embeddings = modelo.encode(preguntas, convert_to_tensor=True)
    return base, preguntas, embeddings

def responder_pregunta(pregunta_usuario, base, preguntas, embeddings):
    pregunta_usuario = pregunta_usuario.lower().strip()
    emb_usuario = modelo.encode(pregunta_usuario, convert_to_tensor=True)
    similitudes = util.cos_sim(emb_usuario, embeddings)[0]
    indice = similitudes.argmax().item()
    return base[preguntas[indice]]
