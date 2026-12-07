# GeoGuessr Country Finder & Meta Analyzer (`geo-test`)

Aplicação Python offline para identificar países do **GeoGuessr** a partir de capturas de tela do Street View e recuperar pistas visuais (*metas*) armazenadas localmente.

## Visão Geral

O projeto opera 100% localmente por padrão:
- **Geolocalização Global (`geolocalizador.py`)**: usa o modelo `geolocal/StreetCLIP` sobre 139 territórios oficiais com *prompt ensembling* em cache, inferência *multi-view* sem espelhamento (para preservar laterais em prints 16:9 sem inverter mão de direção/texto) e calibração de temperatura.
- **Motor Híbrido de Metas (`motor.py`)**: restringe a busca ao Top países do StreetCLIP e ranqueia pistas locais (texto + imagem de referência) usando `google/siglip-base-patch16-384` em 6 recortes da cena. Suporta verificação visual opcional via Ollama (`--usar-vlm`).
- **Interface Desktop (`app.py` + `ui/`)**: aplicação PySide6 que executa o pipeline offline completo (`MotorGeoMeta`: StreetCLIP + SigLIP), exibindo o local mais provável (destaque e carrossel com bandeiras), a lista de metas correspondentes na imagem, visualizador em alta resolução, colagem via `Ctrl+V`, grade de 139 países e alternância de tema claro/escuro.

## Estrutura do Projeto

| Módulo | Responsabilidade |
| :--- | :--- |
| `app.py` | Ponto de entrada da interface desktop PySide6 |
| `ui/` | Pacote de interface (`janela.py`, `componentes.py`, `worker.py`, `temas.py`) |
| `geolocalizador.py` | Classificação dos 139 territórios via StreetCLIP + cache atômico `.npz` |
| `motor.py` | Pipeline híbrido StreetCLIP + SigLIP + filtro opcional VLM e cadastro manual |
| `visao_utils.py` | Utilitários compartilhados de visão, dispositivos CUDA/CPU, recortes e `.npz` atômico |
| `validacao.py` | Validação leve de formato, tamanho e dimensões de imagens (sem importar `torch`) |
| `modelos.py` | Dataclasses tipadas (`PrevisaoPais`, `Meta`, `MetaRanqueada`, `ResultadoAnalise`) |
| `paises.py` | Lista oficial de 139 países/territórios, aliases e códigos de bandeira |
| `database.py` | Persistência SQLite (`metas.db`) com migração segura |
| `baixar_bandeiras.py` | Download paralelo e normalização das bandeiras em `assets/bandeiras/` |
| `scraper.py` | Coleta automatizada de metas do `plonkit.net` via Playwright + BeautifulSoup |
| `indexar.py` | Geração do índice vetorial SigLIP (`indice_siglip.npz`) a partir de `metas.db` |
| `analisar.py` | CLI para rodar o pipeline completo de país + metas em uma imagem |
| `avaliar.py` | Benchmark automatizado (acurácia Top-1/Top-3/Top-5 e latência) |
| `tests/test_core.py` | Testes unitários de validação, utilitários de visão, países, banco e startup |

## Instalação e Preparo Local

```bash
pip install -r requirements.txt
```

1. **Baixar bandeiras (para a interface gráfica):**
   ```bash
   python baixar_bandeiras.py
   ```
2. **Coletar e indexar metas (para o pipeline de metas / CLI):**
   ```bash
   python scraper.py
   python indexar.py
   ```
   Você também pode passar slugs específicos do Plonk It pela linha de comando (sem duplicar metas já salvas):
   ```bash
   python scraper.py brazil romania south-africa japan
   ```

## Execução

- **Interface gráfica:**
  ```bash
  python app.py
  ```
- **Análise via CLI (offline por padrão):**
  ```bash
  python analisar.py caminho/da/imagem.png --top 10
  ```
  Para ativar verificação opcional via Ollama local:
  ```bash
  python analisar.py caminho/da/imagem.png --usar-vlm
  ```

## Benchmark e Testes

- **Executar testes unitários:**
  ```bash
  python -m unittest discover -s tests -v
  ```
- **Executar benchmark de precisão:**
  Organize capturas de tela em `dataset_teste/<Pais>/<arquivo>.png` e execute:
  ```bash
  python avaliar.py --comparar-baseline
  ```
