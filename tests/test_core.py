import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

from database import carregar_todas_metas, inicializar_banco, meta_existe, salvar_meta
from modelos import Meta
from paises import ALIASES_PROMPT_CLIP, PAISES_GEOGUESSR, normalizar_nome_pais, slug_pais
from validacao import validar_imagem_cena, validar_imagem_meta
from visao_utils import (
    gerar_recortes_siglip,
    gerar_visoes_geolocalizacao,
    normalizar_vetor,
    salvar_npz_atomico,
    zscore,
)


class TestValidacaoImagens(unittest.TestCase):
    """Testa as regras de validação de entrada sem dependências de ML."""

    def test_imagem_valida_e_limites(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            caminho_ok = os.path.join(tmpdir, "cena_ok.png")
            Image.new("RGB", (640, 360), color=(10, 20, 30)).save(caminho_ok)

            ok, msg, dims = validar_imagem_cena(caminho_ok)
            self.assertTrue(ok, msg)
            self.assertEqual(dims, (640, 360))

            caminho_peq = os.path.join(tmpdir, "pequena.png")
            Image.new("RGB", (100, 100)).save(caminho_peq)
            ok_peq, _, _ = validar_imagem_cena(caminho_peq)
            self.assertFalse(ok_peq)

            caminho_txt = os.path.join(tmpdir, "invalido.txt")
            with open(caminho_txt, "w", encoding="utf-8") as f:
                f.write("nao e imagem")
            ok_txt, _, _ = validar_imagem_cena(caminho_txt)
            self.assertFalse(ok_txt)

            caminho_corrompido = os.path.join(tmpdir, "corrompido.png")
            with open(caminho_corrompido, "wb") as f:
                f.write(b"bytes invalidos")
            ok_corr, _, _ = validar_imagem_meta(caminho_corrompido)
            self.assertFalse(ok_corr)

            ok_ausente, _, _ = validar_imagem_cena(os.path.join(tmpdir, "nao_existe.png"))
            self.assertFalse(ok_ausente)


class TestVisaoUtils(unittest.TestCase):
    """Testa utilitários vetoriais, recortes multi-view e escrita atômica."""

    def test_normalizar_vetor(self) -> None:
        vet = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        norm = normalizar_vetor(vet)
        self.assertAlmostEqual(float(np.linalg.norm(norm[0])), 1.0, places=5)
        self.assertTrue(np.allclose(norm[1], 0.0))

    def test_zscore_com_mascara(self) -> None:
        vals = np.array([1.0, 2.0, 3.0, 100.0], dtype=np.float32)
        mask = np.array([True, True, True, False], dtype=bool)
        res = zscore(vals, mascara=mask)
        self.assertAlmostEqual(float(res[1]), 0.0, places=5)
        self.assertEqual(float(res[3]), 0.0)

    def test_gerar_visoes_geolocalizacao_widescreen_e_quadrada(self) -> None:
        img_wide = Image.new("RGB", (1920, 1080))
        visoes_wide, pesos_wide = gerar_visoes_geolocalizacao(img_wide, remover_hud=True)
        self.assertEqual(len(visoes_wide), 4)
        self.assertAlmostEqual(float(pesos_wide[0]), 0.35, places=5)
        self.assertAlmostEqual(float(np.sum(pesos_wide)), 1.0, places=5)
        self.assertLess(visoes_wide[0].height, 1080)

        visoes_sem_hud, _ = gerar_visoes_geolocalizacao(img_wide, remover_hud=False)
        self.assertEqual(visoes_sem_hud[0].size, (1920, 1080))

        img_quad = Image.new("RGB", (600, 600))
        visoes_quad, pesos_quad = gerar_visoes_geolocalizacao(img_quad, remover_hud=True)
        self.assertEqual(len(visoes_quad), 2)
        self.assertAlmostEqual(float(np.sum(pesos_quad)), 1.0, places=5)

    def test_gerar_recortes_siglip(self) -> None:
        img = Image.new("RGB", (800, 600))
        recortes = gerar_recortes_siglip(img)
        self.assertEqual(len(recortes), 6)

    def test_salvar_npz_atomico(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            destino = os.path.join(tmpdir, "teste_cache.npz")
            salvar_npz_atomico(destino, a=np.array([1, 2, 3], dtype=np.int32))
            self.assertTrue(os.path.exists(destino))
            with np.load(destino, allow_pickle=False) as dados:
                self.assertEqual(dados["a"].tolist(), [1, 2, 3])


class TestPaisesEDatabase(unittest.TestCase):
    """Testa normalização de países e operações CRUD no SQLite."""

    def test_lista_paises_e_aliases(self) -> None:
        self.assertEqual(len(PAISES_GEOGUESSR), 139)
        self.assertEqual(len(set(PAISES_GEOGUESSR)), 139)
        self.assertEqual(normalizar_nome_pais("Brasil"), "Brazil")
        self.assertEqual(normalizar_nome_pais("japão"), "Japan")
        self.assertEqual(slug_pais("São Tomé and Príncipe"), "sao_tome_and_principe")
        self.assertNotIn("United States", " ".join(ALIASES_PROMPT_CLIP["US Minor Outlying Islands"]))
        self.assertNotIn("India", " ".join(ALIASES_PROMPT_CLIP["British Indian Ocean Territory"]))

    def test_database_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "teste.db")
            inicializar_banco(db_path)
            self.assertFalse(meta_existe("Brasil", "Carnaúba típica do semiárido.", db_path=db_path))
            novo_id = salvar_meta(
                pais="Brasil",
                regiao="Nordeste",
                categoria="Vegetação / Árvores",
                descricao="Carnaúba típica do semiárido.",
                imagem_url=None,
                imagem_local=None,
                fonte_url="manual",
                titulo="Carnaúba",
                origem="manual",
                db_path=db_path,
            )
            self.assertTrue(meta_existe("brasil", "Carnaúba típica do semiárido.", db_path=db_path))
            metas = carregar_todas_metas(db_path)
            self.assertIn(novo_id, metas)
            meta = metas[novo_id]
            self.assertIsInstance(meta, Meta)
            self.assertEqual(meta.pais, "Brasil")
            self.assertEqual(meta.titulo, "Carnaúba")


class TestStartupLeve(unittest.TestCase):
    """Garante que módulos leves da UI não importam torch ou ollama."""

    def test_import_validacao_e_modelos_sem_torch(self) -> None:
        codigo = (
            "import sys, validacao, modelos; "
            "assert 'torch' not in sys.modules; "
            "assert 'ollama' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", codigo], check=False)
        self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
