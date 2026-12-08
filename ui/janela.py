import logging
import os
import tempfile
import time
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from modelos import MetaRanqueada, PrevisaoPais, PrevisaoSubdivisao, ResultadoAnalise
from paises import PAISES_GEOGUESSR, slug_pais
from ui.componentes import (
    PASTA_BANDEIRAS,
    AreaImagemCarregada,
    BotaoMicroestadosToggle,
    BotaoTemaToggle,
    CardMetaResultado,
    CardPaisResultado,
    DialogoImagemAltaRes,
)
from ui.temas import (
    estilo_botao_primario,
    estilo_botao_secundario,
    estilo_botao_sidebar,
    estilo_janela_principal,
    estilo_seta_carrossel,
    obter_paleta,
)
from ui.worker import WorkerAnalise
from validacao import (
    CENA_MAX_H,
    CENA_MAX_W,
    CENA_MIN_H,
    CENA_MIN_W,
    validar_imagem_cena,
)

logger = logging.getLogger(__name__)


class JanelaPrincipal(QMainWindow):
    """Janela principal da aplicação desktop GeoGuessr Country Finder & Meta Analyzer."""

    def __init__(self) -> None:
        """Constrói a interface, atalhos e estado inicial sem carregar modelos pesados."""
        super().__init__()
        self.setWindowTitle("GeoGuessr Country Finder")
        self.resize(1280, 820)
        self.setMinimumSize(940, 680)

        self.tema_escuro = True
        self.priorizar_microestados = False
        self.tela_ativa = "principal"
        self.caminho_imagem_atual: str | None = None
        self._arquivo_temp_paste: str | None = None
        self.cards_resultado: list[CardPaisResultado] = []
        self.cards_meta: list[CardMetaResultado] = []

        self.motor = None
        self.worker: WorkerAnalise | None = None

        self._montar_ui()
        self._configurar_atalhos()
        self._aplicar_tema()
        self._atualizar_destaque_sidebar()

    def _configurar_atalhos(self) -> None:
        self.atalho_colar = QShortcut(QKeySequence.StandardKey.Paste, self)
        self.atalho_colar.activated.connect(self._colar_imagem_clipboard)

    def _colar_imagem_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        mime = clipboard.mimeData()
        if mime is None:
            return

        if mime.hasImage():
            qimg = clipboard.image()
            if qimg.isNull():
                pix = clipboard.pixmap()
                if not pix.isNull():
                    qimg = pix.toImage()

            if not qimg.isNull():
                w, h = qimg.width(), qimg.height()
                if w < CENA_MIN_W or h < CENA_MIN_H:
                    QMessageBox.warning(
                        self,
                        "Imagem muito pequena",
                        f"A imagem colada tem {w}×{h}px. Mínimo permitido: {CENA_MIN_W}×{CENA_MIN_H}px.",
                    )
                    return
                if w > CENA_MAX_W or h > CENA_MAX_H:
                    QMessageBox.warning(
                        self,
                        "Imagem muito grande",
                        f"A imagem colada tem {w}×{h}px. Máximo permitido: {CENA_MAX_W}×{CENA_MAX_H}px.",
                    )
                    return

                pasta_tmp = tempfile.gettempdir()
                novo_tmp = os.path.join(pasta_tmp, f"geometa_paste_{int(time.time() * 1000)}.png")
                if not qimg.save(novo_tmp, "PNG"):
                    QMessageBox.warning(
                        self,
                        "Erro ao colar",
                        "Não foi possível ler a imagem da área de transferência.",
                    )
                    return

                self._limpar_temp_anterior()
                self._arquivo_temp_paste = novo_tmp
                self._trocar_tela("principal")
                self._carregar_caminho_validado(novo_tmp, (w, h), origem="Ctrl+V")
                return

        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    caminho = url.toLocalFile()
                    ok, msg, dims = validar_imagem_cena(caminho)
                    if ok:
                        self._limpar_temp_anterior()
                        self._trocar_tela("principal")
                        self._carregar_caminho_validado(caminho, dims, origem="Ctrl+V")
                        return
                    QMessageBox.warning(self, "Imagem inválida", msg)
                    return

        if mime.hasText():
            candidato = mime.text().strip().strip('"').strip("'")
            if os.path.isfile(candidato):
                ok, msg, dims = validar_imagem_cena(candidato)
                if ok:
                    self._limpar_temp_anterior()
                    self._trocar_tela("principal")
                    self._carregar_caminho_validado(candidato, dims, origem="Ctrl+V")
                    return
                QMessageBox.warning(self, "Imagem inválida", msg)
                return

        self.lbl_status_sb.setText("Nenhuma imagem encontrada na área de transferência (Ctrl+V).")

    def _limpar_temp_anterior(self) -> None:
        if self._arquivo_temp_paste and os.path.exists(self._arquivo_temp_paste):
            try:
                os.remove(self._arquivo_temp_paste)
            except OSError as exc:
                logger.warning("Falha ao remover arquivo temporário %s: %s", self._arquivo_temp_paste, exc)
        self._arquivo_temp_paste = None

    def closeEvent(self, event) -> None:
        """Remove eventuais prints temporários colados antes de encerrar a janela."""
        self._limpar_temp_anterior()
        super().closeEvent(event)

    def _montar_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout_geral = QHBoxLayout(central)
        layout_geral.setContentsMargins(0, 0, 0, 0)
        layout_geral.setSpacing(0)

        self.sidebar = QFrame()
        self.sidebar.setObjectName("SidebarFrame")
        self.sidebar.setFixedWidth(220)
        sb_layout = QVBoxLayout(self.sidebar)
        sb_layout.setContentsMargins(12, 16, 12, 14)
        sb_layout.setSpacing(6)

        self.lbl_app_titulo = QLabel("GeoFinder")
        sb_layout.addWidget(self.lbl_app_titulo)

        self.btn_sb_carregar = self._criar_botao_sidebar("📷  Carregar Imagem")
        self.btn_sb_carregar.clicked.connect(self._acao_sidebar_carregar)
        sb_layout.addWidget(self.btn_sb_carregar)

        self.btn_sb_colar = self._criar_botao_sidebar("📋  Colar (Ctrl+V)")
        self.btn_sb_colar.clicked.connect(self._colar_imagem_clipboard)
        sb_layout.addWidget(self.btn_sb_colar)

        self.btn_sb_ler = self._criar_botao_sidebar("▶  Iniciar Leitura")
        self.btn_sb_ler.clicked.connect(self._iniciar_leitura)
        sb_layout.addWidget(self.btn_sb_ler)

        self.div1 = QFrame()
        self.div1.setFrameShape(QFrame.Shape.HLine)
        sb_layout.addWidget(self.div1)

        self.btn_sb_paises = self._criar_botao_sidebar("🌐  Listar Países")
        self.btn_sb_paises.clicked.connect(lambda: self._trocar_tela("paises"))
        sb_layout.addWidget(self.btn_sb_paises)

        self.div2 = QFrame()
        self.div2.setFrameShape(QFrame.Shape.HLine)
        sb_layout.addWidget(self.div2)

        self.btn_sb_tema = BotaoTemaToggle()
        self.btn_sb_tema.toggled.connect(self._alternar_tema)
        sb_layout.addWidget(self.btn_sb_tema)

        self.btn_sb_microestados = BotaoMicroestadosToggle()
        self.btn_sb_microestados.toggled.connect(self._alternar_microestados)
        sb_layout.addWidget(self.btn_sb_microestados)

        sb_layout.addStretch()

        self.lbl_status_sb = QLabel("Pronto. Use Ctrl+V ou Carregar Imagem.")
        self.lbl_status_sb.setWordWrap(True)
        sb_layout.addWidget(self.lbl_status_sb)

        layout_geral.addWidget(self.sidebar)

        self.stack = QStackedWidget()
        self.pagina_principal = self._criar_pagina_principal()
        self.pagina_paises = self._criar_pagina_paises()

        self.stack.addWidget(self.pagina_principal)
        self.stack.addWidget(self.pagina_paises)
        layout_geral.addWidget(self.stack, 1)

    @staticmethod
    def _criar_botao_sidebar(texto: str) -> QPushButton:
        btn = QPushButton(texto)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(40)
        return btn

    def _criar_pagina_principal(self) -> QWidget:
        pag = QWidget()
        layout = QVBoxLayout(pag)
        layout.setContentsMargins(18, 14, 18, 12)
        layout.setSpacing(8)

        self.area_imagem = AreaImagemCarregada()
        self.area_imagem.clicou_para_carregar.connect(self._selecionar_imagem_cena)
        layout.addWidget(self.area_imagem, 1)

        barra_meio = QHBoxLayout()
        barra_meio.setContentsMargins(2, 2, 2, 2)
        barra_meio.setSpacing(10)

        self.lbl_pais_prefixo = QLabel("Local mais provável:")
        barra_meio.addWidget(self.lbl_pais_prefixo)

        self.lbl_pais_resultado = QLabel("—")
        self.lbl_pais_resultado.setWordWrap(True)
        self.lbl_pais_resultado.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        barra_meio.addWidget(self.lbl_pais_resultado, 1)

        self.btn_fullscreen = QPushButton("⛶  Alta Resolução")
        self.btn_fullscreen.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fullscreen.setEnabled(False)
        self.btn_fullscreen.setFixedHeight(36)
        self.btn_fullscreen.clicked.connect(self._abrir_fullscreen)
        barra_meio.addWidget(self.btn_fullscreen)

        self.btn_iniciar_meio = QPushButton("▶  Iniciar Leitura")
        self.btn_iniciar_meio.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_iniciar_meio.setEnabled(False)
        self.btn_iniciar_meio.setFixedHeight(36)
        self.btn_iniciar_meio.clicked.connect(self._iniciar_leitura)
        barra_meio.addWidget(self.btn_iniciar_meio)

        layout.addLayout(barra_meio)

        barra_subdiv = QHBoxLayout()
        barra_subdiv.setContentsMargins(2, 0, 2, 2)
        barra_subdiv.setSpacing(10)

        self.lbl_subdiv_prefixo = QLabel("Subdivisão provável:")
        barra_subdiv.addWidget(self.lbl_subdiv_prefixo)

        self.lbl_subdiv_resultado = QLabel("—")
        self.lbl_subdiv_resultado.setWordWrap(True)
        self.lbl_subdiv_resultado.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        barra_subdiv.addWidget(self.lbl_subdiv_resultado, 1)

        layout.addLayout(barra_subdiv)

        carrossel_box = QHBoxLayout()
        carrossel_box.setContentsMargins(0, 0, 0, 0)
        carrossel_box.setSpacing(6)

        self.btn_scroll_esq = QPushButton("‹")
        self.btn_scroll_esq.setFixedSize(30, 128)
        self.btn_scroll_esq.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_scroll_esq.clicked.connect(lambda: self._rolar_resultados(-220))
        carrossel_box.addWidget(self.btn_scroll_esq)

        self.scroll_res = QScrollArea()
        self.scroll_res.setWidgetResizable(True)
        self.scroll_res.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_res.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_res.setFixedHeight(144)

        self.container_res = QWidget()
        self.layout_res = QHBoxLayout(self.container_res)
        self.layout_res.setContentsMargins(2, 2, 2, 2)
        self.layout_res.setSpacing(10)
        self.layout_res.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.scroll_res.setWidget(self.container_res)
        carrossel_box.addWidget(self.scroll_res, 1)

        self.btn_scroll_dir = QPushButton("›")
        self.btn_scroll_dir.setFixedSize(30, 128)
        self.btn_scroll_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_scroll_dir.clicked.connect(lambda: self._rolar_resultados(220))
        carrossel_box.addWidget(self.btn_scroll_dir)

        layout.addLayout(carrossel_box)

        self.lbl_metas_titulo = QLabel("Metas encontrados na imagem")
        layout.addWidget(self.lbl_metas_titulo)

        self.scroll_metas = QScrollArea()
        self.scroll_metas.setWidgetResizable(True)
        self.scroll_metas.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_metas.setFixedHeight(175)

        self.container_metas = QWidget()
        self.layout_metas = QVBoxLayout(self.container_metas)
        self.layout_metas.setContentsMargins(6, 6, 6, 6)
        self.layout_metas.setSpacing(8)
        self.layout_metas.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.lbl_metas_vazio = QLabel(
            "Carregue uma imagem e clique em \"Iniciar Leitura\" para listar os metas correspondentes."
        )
        self.lbl_metas_vazio.setWordWrap(True)
        self.lbl_metas_vazio.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layout_metas.addWidget(self.lbl_metas_vazio)

        self.scroll_metas.setWidget(self.container_metas)
        layout.addWidget(self.scroll_metas)

        self._popular_cards_vazios()
        return pag

    def _popular_cards_vazios(self, qtd: int = 5) -> None:
        self._limpar_cards_resultado()
        for _ in range(qtd):
            card = CardPaisResultado()
            self.cards_resultado.append(card)
            self.layout_res.addWidget(card)
        self._aplicar_tema_cards()

    def _limpar_cards_resultado(self) -> None:
        self.cards_resultado.clear()
        while self.layout_res.count():
            item = self.layout_res.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _limpar_cards_meta(self, mensagem_vazio: str = "") -> None:
        self.cards_meta.clear()
        while self.layout_metas.count():
            item = self.layout_metas.takeAt(0)
            w = item.widget()
            if w is not None and w is not self.lbl_metas_vazio:
                w.setParent(None)
                w.deleteLater()

        if mensagem_vazio:
            self.lbl_metas_vazio.setText(mensagem_vazio)
            if self.lbl_metas_vazio.parent() is not self.container_metas:
                self.layout_metas.addWidget(self.lbl_metas_vazio)
            self.lbl_metas_vazio.show()
        else:
            self.lbl_metas_vazio.hide()

    def _rolar_resultados(self, delta: int) -> None:
        bar = self.scroll_res.horizontalScrollBar()
        bar.setValue(bar.value() + delta)

    def _criar_pagina_paises(self) -> QWidget:
        pag = QWidget()
        layout = QVBoxLayout(pag)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        self.lbl_paises_titulo = QLabel(f"Países e Territórios no GeoGuessr ({len(PAISES_GEOGUESSR)})")
        layout.addWidget(self.lbl_paises_titulo)

        self.scroll_paises = QScrollArea()
        self.scroll_paises.setWidgetResizable(True)
        self.scroll_paises.setFrameShape(QFrame.Shape.NoFrame)

        conteudo = QWidget()
        self.grid_paises = QGridLayout(conteudo)
        self.grid_paises.setContentsMargins(4, 4, 12, 16)
        self.grid_paises.setHorizontalSpacing(18)
        self.grid_paises.setVerticalSpacing(20)

        self.itens_paises_ui: list[tuple[QFrame, QLabel]] = []
        flag_w, flag_h = 192, 120

        for idx, pais in enumerate(PAISES_GEOGUESSR):
            linha = idx // 4
            coluna = idx % 4

            celula = QWidget()
            v = QVBoxLayout(celula)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(6)
            v.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

            moldura_band = QFrame()
            moldura_band.setFixedSize(flag_w + 8, flag_h + 8)
            vb = QVBoxLayout(moldura_band)
            vb.setContentsMargins(4, 4, 4, 4)
            vb.setAlignment(Qt.AlignmentFlag.AlignCenter)

            lbl_band = QLabel()
            lbl_band.setFixedSize(flag_w, flag_h)
            lbl_band.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caminho_band = os.path.join(PASTA_BANDEIRAS, f"{slug_pais(pais)}.png")
            if os.path.exists(caminho_band):
                pix = QPixmap(caminho_band).scaled(
                    flag_w, flag_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                lbl_band.setPixmap(pix)
            else:
                lbl_band.setText(pais)
            vb.addWidget(lbl_band)

            lbl_nome = QLabel(pais)
            lbl_nome.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_nome.setWordWrap(True)
            lbl_nome.setFixedWidth(flag_w + 12)

            v.addWidget(moldura_band)
            v.addWidget(lbl_nome)

            self.grid_paises.addWidget(
                celula, linha, coluna, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter
            )
            self.itens_paises_ui.append((moldura_band, lbl_nome))

        for c in range(4):
            self.grid_paises.setColumnStretch(c, 1)

        self.scroll_paises.setWidget(conteudo)
        layout.addWidget(self.scroll_paises, 1)
        return pag

    def _trocar_tela(self, destino: str) -> None:
        self.tela_ativa = destino
        if destino == "principal":
            self.stack.setCurrentWidget(self.pagina_principal)
        elif destino == "paises":
            self.stack.setCurrentWidget(self.pagina_paises)
        self._atualizar_destaque_sidebar()

    def _acao_sidebar_carregar(self) -> None:
        estava_em_outra = self.tela_ativa != "principal"
        self._trocar_tela("principal")
        if not estava_em_outra or not self.caminho_imagem_atual:
            self._selecionar_imagem_cena()

    def _alternar_tema(self, escuro: bool) -> None:
        self.tema_escuro = bool(escuro)
        self._aplicar_tema()

    def _alternar_microestados(self, ativado: bool) -> None:
        self.priorizar_microestados = bool(ativado)
        estado = "ON (mapas comunitários)" if self.priorizar_microestados else "OFF (mapas padrão)"
        self.lbl_status_sb.setText(f"Priorização de microestados: {estado}.")

    def _aplicar_tema(self) -> None:
        p = obter_paleta(self.tema_escuro)

        self.setStyleSheet(estilo_janela_principal(p))
        self.sidebar.setStyleSheet(
            f"#SidebarFrame {{ background-color: {p['sidebar']}; border-right: 1px solid {p['border']}; }}"
        )
        self.lbl_app_titulo.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text']}; font-size: 18px; "
            f"font-weight: 700; padding: 4px 10px 10px 10px; }}"
        )
        self.lbl_status_sb.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text_muted']}; font-size: 11px; padding: 4px 6px; }}"
        )
        for div in (self.div1, self.div2):
            div.setStyleSheet(f"QFrame {{ background-color: {p['border']}; max-height: 1px; border: none; }}")

        self.area_imagem.aplicar_tema(p)
        self.lbl_pais_prefixo.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text']}; font-size: 15px; font-weight: 700; }}"
        )
        self.lbl_pais_resultado.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text']}; font-size: 14px; }}"
        )
        self.lbl_subdiv_prefixo.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text_muted']}; font-size: 13px; font-weight: 700; }}"
        )
        self.lbl_subdiv_resultado.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text']}; font-size: 13px; }}"
        )
        self.lbl_metas_titulo.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text']}; font-size: 14px; font-weight: 700; }}"
        )
        self.scroll_metas.setStyleSheet(
            f"QScrollArea {{ background-color: {p['bg']}; border: 1px solid {p['border']}; border-radius: 8px; }}"
        )
        self.lbl_metas_vazio.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text_muted']}; font-size: 13px; padding: 16px; }}"
        )

        self.btn_fullscreen.setStyleSheet(estilo_botao_secundario(p))
        self.btn_iniciar_meio.setStyleSheet(estilo_botao_primario(p))

        estilo_seta = estilo_seta_carrossel(p)
        self.btn_scroll_esq.setStyleSheet(estilo_seta)
        self.btn_scroll_dir.setStyleSheet(estilo_seta)

        self._aplicar_tema_cards()

        self.lbl_paises_titulo.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text']}; font-size: 18px; font-weight: 700; }}"
        )
        for moldura_band, lbl_nome in self.itens_paises_ui:
            moldura_band.setStyleSheet(
                f"QFrame {{ background-color: {p['surface']}; border: 1px solid {p['border']}; border-radius: 8px; }}"
            )
            lbl_nome.setStyleSheet(
                f"QLabel {{ background: transparent; color: {p['text']}; font-size: 13px; font-weight: 500; }}"
            )

        self._atualizar_destaque_sidebar()
        self.btn_sb_tema.update()
        self.btn_sb_microestados.definir_tema_escuro(self.tema_escuro)

    def _aplicar_tema_cards(self) -> None:
        p = obter_paleta(self.tema_escuro)
        for card in self.cards_resultado:
            card.aplicar_tema(p)
        for card_meta in self.cards_meta:
            card_meta.aplicar_tema(p)

    def _atualizar_destaque_sidebar(self) -> None:
        p = obter_paleta(self.tema_escuro)
        mapa = [
            (self.btn_sb_carregar, self.tela_ativa == "principal"),
            (self.btn_sb_colar, False),
            (self.btn_sb_ler, False),
            (self.btn_sb_paises, self.tela_ativa == "paises"),
        ]
        for btn, ativo in mapa:
            btn.setStyleSheet(estilo_botao_sidebar(p, ativo))

    def _selecionar_imagem_cena(self) -> None:
        caminho, _ = QFileDialog.getOpenFileName(
            self,
            "Carregar imagem do GeoGuessr",
            "",
            "Imagens (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if not caminho:
            return

        ok, msg, dims = validar_imagem_cena(caminho)
        if not ok:
            QMessageBox.warning(self, "Imagem fora dos limites permitidos", msg)
            return

        self._limpar_temp_anterior()
        self._carregar_caminho_validado(caminho, dims, origem="arquivo")

    def _carregar_caminho_validado(self, caminho: str, dims: tuple[int, int] | None, origem: str) -> None:
        self.caminho_imagem_atual = caminho
        self.area_imagem.definir_imagem(caminho)
        self.btn_fullscreen.setEnabled(True)
        self.btn_iniciar_meio.setEnabled(True)
        self.lbl_pais_resultado.setText("—  (clique em \"Iniciar Leitura\")")
        self.lbl_subdiv_resultado.setText("—")
        self._popular_cards_vazios()
        self._limpar_cards_meta(
            "Clique em \"Iniciar Leitura\" para identificar o local e listar metas correspondentes."
        )
        dim_txt = f"{dims[0]}×{dims[1]}px" if dims else ""
        self.lbl_status_sb.setText(f"Imagem carregada via {origem} ({dim_txt}).")

    def _abrir_fullscreen(self) -> None:
        if not self.caminho_imagem_atual:
            return
        dlg = DialogoImagemAltaRes(self.caminho_imagem_atual, self.tema_escuro, self)
        dlg.exec()

    def _iniciar_leitura(self) -> None:
        if self.tela_ativa != "principal":
            self._trocar_tela("principal")

        if not self.caminho_imagem_atual:
            QMessageBox.information(
                self,
                "Nenhuma imagem",
                "Carregue uma imagem ou pressione Ctrl+V antes de iniciar a leitura.",
            )
            return

        if self.worker is not None and self.worker.isRunning():
            return

        self._definir_ocupado(True, "Iniciando leitura...")
        self.lbl_pais_resultado.setText("Analisando...")
        self.lbl_subdiv_resultado.setText("Analisando...")
        self._limpar_cards_meta("Identificando local mais provável e buscando metas correspondentes...")

        self.worker = WorkerAnalise(
            self.motor,
            self.caminho_imagem_atual,
            priorizar_microestados=self.priorizar_microestados,
        )
        self.worker.status_atualizado.connect(self.lbl_status_sb.setText)
        self.worker.concluido.connect(self._ao_concluir_leitura)
        self.worker.erro.connect(self._ao_erro_leitura)
        self.worker.start()

    def _ao_concluir_leitura(self, payload: dict) -> None:
        if payload.get("motor") is not None:
            self.motor = payload["motor"]

        resultado: ResultadoAnalise = payload["resultado"]
        self._definir_ocupado(False, f"Leitura concluída em {resultado.tempo_s:.1f}s.")

        paises: list[PrevisaoPais] = resultado.paises
        if paises:
            top_texto = "   |   ".join(f"{prev.pais} ({prev.confianca_pct:.1f}%)" for prev in paises[:4])
            self.lbl_pais_resultado.setText(top_texto)

            self._limpar_cards_resultado()
            for i, prev in enumerate(paises):
                card = CardPaisResultado(previsao=prev, destaque=(i == 0))
                self.cards_resultado.append(card)
                self.layout_res.addWidget(card)
        else:
            self.lbl_pais_resultado.setText("Nenhum país identificado")
            self._popular_cards_vazios()

        subdivisoes: list[PrevisaoSubdivisao] = resultado.subdivisoes
        if subdivisoes:
            sub_txt = "   |   ".join(
                f"{sub.subdivisao} ({sub.confianca_pct:.1f}%)" for sub in subdivisoes[:4]
            )
            self.lbl_subdiv_resultado.setText(sub_txt)
        elif paises:
            self.lbl_subdiv_resultado.setText(f"— (sem subdivisões principais mapeadas para {paises[0].pais})")
        else:
            self.lbl_subdiv_resultado.setText("—")

        self._preencher_metas_resultado(resultado.metas, resultado.sem_metas_no_banco, resultado.paises_alvo_metas)
        self._aplicar_tema_cards()

    def _preencher_metas_resultado(
        self,
        metas: list[MetaRanqueada],
        sem_metas_no_banco: bool,
        paises_alvo: list[str],
    ) -> None:
        if metas:
            self._limpar_cards_meta()
            for meta in metas:
                card_meta = CardMetaResultado(meta)
                self.cards_meta.append(card_meta)
                self.layout_metas.addWidget(card_meta)
            return

        alvos_txt = ", ".join(paises_alvo) if paises_alvo else "o local identificado"
        if sem_metas_no_banco:
            aviso = (
                f"Ainda não há metas cadastrados/indexados no banco local para {alvos_txt}.\n"
                "Execute `python scraper.py` e `python indexar.py` (ou cadastre metas no banco) "
                "para listar as pistas correspondentes aqui."
            )
        else:
            aviso = f"Nenhum meta correspondente foi encontrado para {alvos_txt}."
        self._limpar_cards_meta(aviso)

    def _ao_erro_leitura(self, msg: str) -> None:
        self._definir_ocupado(False, "Erro na leitura.")
        self.lbl_pais_resultado.setText("Erro durante a análise.")
        self.lbl_subdiv_resultado.setText("—")
        self._limpar_cards_meta("Não foi possível analisar os metas desta imagem.")
        QMessageBox.critical(self, "Erro na leitura", msg)

    def _definir_ocupado(self, ocupado: bool, status: str) -> None:
        self.lbl_status_sb.setText(status)
        self.btn_sb_ler.setEnabled(not ocupado)
        self.btn_iniciar_meio.setEnabled((not ocupado) and bool(self.caminho_imagem_atual))
        self.btn_sb_carregar.setEnabled(not ocupado)
        self.btn_sb_colar.setEnabled(not ocupado)
