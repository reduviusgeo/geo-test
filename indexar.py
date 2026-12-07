import os
import sqlite3
import time
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

DB_PATH = "metas.db"
INDICE_PATH = "indice_siglip.npz"
MODELO_SIGLIP = "google/siglip-base-patch16-384"


def extrair_tensor(saida):
    """Compatível com Transformers v4 (retorna Tensor) e v5 (retorna Output com pooler_output)."""
    if isinstance(saida, torch.Tensor):
        return saida
    if hasattr(saida, "pooler_output") and saida.pooler_output is not None:
        return saida.pooler_output
    if hasattr(saida, "image_embeds") and saida.image_embeds is not None:
        return saida.image_embeds
    if hasattr(saida, "text_embeds") and saida.text_embeds is not None:
        return saida.text_embeds
    return saida[0]


def normalizar(vetor: np.ndarray) -> np.ndarray:
    norma = np.linalg.norm(vetor, axis=-1, keepdims=True)
    return vetor / np.clip(norma, 1e-12, None)


def carregar_metas():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, pais, descricao, imagem_local FROM metas ORDER BY id")
    linhas = cursor.fetchall()
    conn.close()
    return linhas


def main():
    metas = carregar_metas()
    total = len(metas)
    if total == 0:
        print("Nenhuma meta encontrada no banco metas.db.")
        return

    print(f"Carregando modelo SigLIP ({MODELO_SIGLIP}) na CPU...")
    print("(Na primeira execução, o download de ~800 MB pode levar alguns minutos.)")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODELO_SIGLIP)
    model = AutoModel.from_pretrained(MODELO_SIGLIP)
    model.eval()
    print(f"Modelo carregado em {time.time() - t0:.1f}s.")

    ids = []
    embs_texto = []
    embs_imagem = []
    tem_imagem = []

    dim = None
    inicio = time.time()

    for i, (meta_id, pais, descricao, imagem_local) in enumerate(metas, start=1):
        # 1. Embedding do texto (descrição em inglês do Plonk It)
        inputs_txt = processor(
            text=[descricao],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            feat_txt = extrair_tensor(model.get_text_features(**inputs_txt))
        vec_txt = normalizar(feat_txt.cpu().numpy().astype(np.float32))[0]

        if dim is None:
            dim = vec_txt.shape[0]

        # 2. Embedding da imagem de referência (se existir e abrir corretamente)
        vec_img = np.zeros(dim, dtype=np.float32)
        ok_img = False
        if imagem_local and os.path.exists(imagem_local):
            try:
                img = Image.open(imagem_local).convert("RGB")
                inputs_img = processor(images=img, return_tensors="pt")
                with torch.no_grad():
                    feat_img = extrair_tensor(model.get_image_features(**inputs_img))
                vec_img = normalizar(feat_img.cpu().numpy().astype(np.float32))[0]
                ok_img = True
            except Exception as e:
                print(f"  [Aviso] Falha ao ler imagem {imagem_local}: {e}")

        ids.append(meta_id)
        embs_texto.append(vec_txt)
        embs_imagem.append(vec_img)
        tem_imagem.append(ok_img)

        if i % 20 == 0 or i == total:
            decorrido = time.time() - inicio
            print(f"[{i}/{total}] Processado ({pais}) - {decorrido:.1f}s")

    np.savez_compressed(
        INDICE_PATH,
        modelo=np.array(MODELO_SIGLIP),
        ids=np.array(ids, dtype=np.int32),
        emb_texto=np.vstack(embs_texto).astype(np.float32),
        emb_imagem=np.vstack(embs_imagem).astype(np.float32),
        tem_imagem=np.array(tem_imagem, dtype=bool),
    )

    total_imgs = int(sum(tem_imagem))
    print(f"\nÍndice salvo com sucesso em '{INDICE_PATH}'!")
    print(f"Total indexado: {total} metas ({total_imgs} com imagem válida).")


if __name__ == "__main__":
    main()
