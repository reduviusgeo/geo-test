import logging
import os
import time
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoModel, AutoProcessor

from database import DB_PATH, carregar_todas_metas
from visao_utils import (
    extrair_tensor,
    normalizar_vetor,
    salvar_npz_atomico,
    selecionar_dispositivo,
)

logger = logging.getLogger(__name__)

INDICE_PATH = "indice_siglip.npz"
MODELO_SIGLIP = "google/siglip-base-patch16-384"


def _mover_inputs(inputs: dict, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Move tensores do SigLIP para o dispositivo e precisão numérica selecionados.

    Args:
        inputs: Dicionário de tensores gerado pelo `AutoProcessor`.
        device: Dispositivo de execução alvo.
        dtype: Tipo de ponto flutuante usado no modelo.

    Returns:
        Dicionário com tensores no dispositivo configurado.
    """
    return {
        chave: (
            valor.to(device=device, dtype=dtype)
            if valor.is_floating_point()
            else valor.to(device=device)
        )
        for chave, valor in inputs.items()
    }


def indexar_banco(db_path: str = DB_PATH, indice_path: str = INDICE_PATH) -> None:
    """Gera embeddings de texto e imagem via SigLIP para todas as metas e salva atomicamente.

    Args:
        db_path: Caminho do banco SQLite contendo as metas.
        indice_path: Caminho de saída para o arquivo `.npz` compactado.
    """
    metas_dict = carregar_todas_metas(db_path)
    metas = [metas_dict[mid] for mid in sorted(metas_dict)]
    total = len(metas)
    if total == 0:
        print(f"Nenhuma meta encontrada no banco {db_path}.")
        return

    device = selecionar_dispositivo()
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"Carregando modelo SigLIP ({MODELO_SIGLIP}) em {device.type.upper()}...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODELO_SIGLIP)
    model = AutoModel.from_pretrained(MODELO_SIGLIP)
    model.to(device=device, dtype=dtype)
    model.eval()
    print(f"Modelo carregado em {time.time() - t0:.1f}s.")

    ids: list[int] = []
    embs_texto: list[np.ndarray] = []
    embs_imagem: list[np.ndarray] = []
    tem_imagem: list[bool] = []

    dim: int | None = None
    inicio = time.time()

    for i, meta in enumerate(metas, start=1):
        texto = f"{meta.titulo}. {meta.descricao}" if meta.titulo else meta.descricao
        inputs_txt = processor(
            text=[texto],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs_txt_dev = _mover_inputs(inputs_txt, device, dtype)
        with torch.inference_mode():
            feat_txt = extrair_tensor(model.get_text_features(**inputs_txt_dev))
        vec_txt = normalizar_vetor(feat_txt.float().cpu().numpy().astype(np.float32))[0]

        if dim is None:
            dim = int(vec_txt.shape[0])

        vec_img = np.zeros(dim, dtype=np.float32)
        ok_img = False
        if meta.imagem_local and os.path.exists(meta.imagem_local):
            try:
                with Image.open(meta.imagem_local) as arquivo_img:
                    img = arquivo_img.convert("RGB")
                inputs_img = processor(images=img, return_tensors="pt")
                inputs_img_dev = _mover_inputs(inputs_img, device, dtype)
                with torch.inference_mode():
                    feat_img = extrair_tensor(model.get_image_features(**inputs_img_dev))
                vec_img = normalizar_vetor(feat_img.float().cpu().numpy().astype(np.float32))[0]
                ok_img = True
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                logger.warning("Falha ao ler imagem %s: %s", meta.imagem_local, exc)

        ids.append(meta.id)
        embs_texto.append(vec_txt)
        embs_imagem.append(vec_img)
        tem_imagem.append(ok_img)

        if i % 20 == 0 or i == total:
            decorrido = time.time() - inicio
            print(f"[{i}/{total}] Processado ({meta.pais}) - {decorrido:.1f}s")

    salvar_npz_atomico(
        indice_path,
        modelo=np.array(MODELO_SIGLIP),
        ids=np.array(ids, dtype=np.int32),
        emb_texto=np.vstack(embs_texto).astype(np.float32),
        emb_imagem=np.vstack(embs_imagem).astype(np.float32),
        tem_imagem=np.array(tem_imagem, dtype=bool),
    )

    total_imgs = int(sum(tem_imagem))
    print(f"\nÍndice salvo com sucesso em '{indice_path}'!")
    print(f"Total indexado: {total} metas ({total_imgs} com imagem válida).")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    indexar_banco()
