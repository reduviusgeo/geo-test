import os
import sys
import tempfile
import time
from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal, QSize
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from geolocalizador import GeolocalizadorStreetCLIP
from motor import (
    CENA_MAX_H,
    CENA_MAX_MB,
    CENA_MAX_W,
    CENA_MIN_H,
    CENA_MIN_W,
    validar_imagem_cena,
)
from paises import PAISES_GEOGUESSR, slug_pais

PASTA_BANDEIRAS = os.path.join("assets", "bandeiras")

# Paletas de tema (fundo cinza escuro/branco + texto branco/preto)
TEMAS = {
    "escuro": {
        "bg": "#181a1d",
        "sidebar": "#202327",
        "surface": "#252930",
        "surface_hover": "#2f343d",
        "active_pill": "#353c48",
        "border": "#343a44",
        "text": "#ffffff",
        "text_muted": "#b4bbc6",
        "accent": "#3b82f6",
    },
    "claro": {
        "bg": "#ffffff",
        "sidebar": "#f2f4f7",
        "surface": "#e8ecf2",
        "surface_hover": "#dde3ec",
        "active_pill": "#d5dfee",
        "border": "#cbd2dc",
        "text": "#000000",
        "text_muted": "#4a515c",
        "accent": "#2563eb",
    },
}


# ---------------------------------------------------------------------------
# Worker em segundo plano (executa StreetCLIP sem travar a interface)
# ---------------------------------------------------------------------------

class WorkerGeolocalizacao(QThread):
    status_atualizado = Signal(str)
    concluido = Signal(dict)
    erro = Signal(str)

    def __init__(self, geo: GeolocalizadorStreetCLIP, caminho_imagem: str):
        super().__init__()
        self.geo = geo
        self.caminho_imagem = caminho_imagem

    def run(self):
        try:
            t0 = time.time()
            if not self.geo.esta_carregado():
                self.geo.carregar(callback_status=self.status_atualizado.emit)

            self.status_atualizado.emit("Analisando imagem entre os 139 países (StreetCLIP)...")
            img = Image.open(self.caminho_imagem).convert("RGB")
            paises = self.geo.prever_paises(img, top_n=6)

            self.concluido.emit({
                "paises": paises,
                "tempo_s": round(time.time() - t0, 1),
            })
        except Exception as e:
            self.erro.emit(str(e))


# ---------------------------------------------------------------------------
# Diálogo de visualização em alta resolução (Fullscreen / Zoom)
# ---------------------------------------------------------------------------

class DialogoImagemAltaRes(QDialog):
    def __init__(self, caminho_imagem: str, tema_escuro: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Visualização em Alta Resolução")
        self.resize(1200, 780)
        self.pixmap_original = QPixmap(caminho_imagem)
        self.escala = 1.0
        self.ajustar_tela = True

        t = TEMAS["escuro" if tema_escuro else "claro"]
        self.setStyleSheet(f"QDialog {{ background-color: {t['bg']}; color: {t['text']}; }}")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        barra = QHBoxLayout()
        info = QLabel(
            f"{os.path.basename(caminho_imagem)}  —  "
            f"{self.pixmap_original.width()} × {self.pixmap_original.height()} px"
        )
        info.setStyleSheet(f"color: {t['text']}; font-weight: 600;")
        barra.addWidget(info)
        barra.addStretch()

        for texto, fn in [
            ("Ajustar", self._ajustar),
            ("100%", self._zoom_real),
            ("−", lambda: self._aplicar_zoom(0.8)),
            ("+", lambda: self._aplicar_zoom(1.25)),
            ("Fechar", self.close),
        ]:
            btn = QPushButton(texto)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background: {t['surface']}; color: {t['text']}; "
                f"border: 1px solid {t['border']}; border-radius: 6px; padding: 6px 12px; }}"
                f"QPushButton:hover {{ background: {t['surface_hover']}; }}"
            )
            btn.clicked.connect(fn)
            barra.addWidget(btn)
        layout.addLayout(barra)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setStyleSheet(f"QScrollArea {{ border: 1px solid {t['border']}; background: {t['bg']}; }}")

        self.lbl_img = QLabel()
        self.lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setWidget(self.lbl_img)
        layout.addWidget(self.scroll, 1)

        self._renderizar()

    def _ajustar(self):
        self.ajustar_tela = True
        self._renderizar()

    def _zoom_real(self):
        self.ajustar_tela = False
        self.escala = 1.0
        self._renderizar()

    def _aplicar_zoom(self, fator: float):
        if self.ajustar_tela:
            avail = self.scroll.viewport().size()
            if self.pixmap_original.width() > 0 and self.pixmap_original.height() > 0:
                self.escala = min(
                    avail.width() / self.pixmap_original.width(),
                    avail.height() / self.pixmap_original.height(),
                )
            self.ajustar_tela = False
        self.escala = max(0.15, min(5.0, self.escala * fator))
        self._renderizar()

    def _renderizar(self):
        if self.pixmap_original.isNull():
            return
        if self.ajustar_tela:
            avail = self.scroll.viewport().size()
            alvo = QSize(max(avail.width() - 16, 200), max(avail.height() - 16, 200))
            pix = self.pixmap_original.scaled(
                alvo, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        else:
            w = max(1, int(self.pixmap_original.width() * self.escala))
            h = max(1, int(self.pixmap_original.height() * self.escala))
            pix = self.pixmap_original.scaled(
                w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        self.lbl_img.setPixmap(pix)
        self.lbl_img.resize(pix.size())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.ajustar_tela:
            self._renderizar()

    def wheelEvent(self, event):
        if event.angleDelta().y() > 0:
            self._aplicar_zoom(1.15)
        else:
            self._aplicar_zoom(0.87)


# ---------------------------------------------------------------------------
# Retângulo da imagem carregada (adapta as bordas à proporção real da imagem)
# ---------------------------------------------------------------------------

class AreaImagemCarregada(QWidget):
    clicou_para_carregar = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixmap_original: QPixmap | None = None
        self.tema_atual = TEMAS["escuro"]

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(260)

        self.layout_raiz = QVBoxLayout(self)
        self.layout_raiz.setContentsMargins(0, 0, 0, 0)
        self.layout_raiz.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.moldura = QFrame()
        self.moldura.setCursor(Qt.CursorShape.PointingHandCursor)
        self.moldura.mousePressEvent = lambda e: self.clicou_para_carregar.emit()

        layout_m = QVBoxLayout(self.moldura)
        layout_m.setContentsMargins(4, 4, 4, 4)
        layout_m.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_conteudo = QLabel()
        self.lbl_conteudo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout_m.addWidget(self.lbl_conteudo)

        self.layout_raiz.addWidget(self.moldura)
        self._mostrar_vazio()

    def aplicar_tema(self, paleta: dict):
        self.tema_atual = paleta
        self.moldura.setStyleSheet(
            f"QFrame {{ background-color: {paleta['surface']}; "
            f"border: 2px solid {paleta['border']}; border-radius: 10px; }}"
        )
        self.lbl_conteudo.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {paleta['text_muted']}; font-size: 14px; }}"
        )

    def _mostrar_vazio(self):
        self.pixmap_original = None
        self.lbl_conteudo.setMinimumSize(0, 0)
        self.lbl_conteudo.setMaximumSize(16777215, 16777215)
        self.lbl_conteudo.setWordWrap(True)
        self.lbl_conteudo.setPixmap(QPixmap())
        self.lbl_conteudo.setText(
            "Nenhuma imagem carregada\n\n"
            "Clique em \"Carregar Imagem\", clique aqui ou pressione Ctrl+V para colar um print\n"
            f"Limites: {CENA_MIN_W}×{CENA_MIN_H}px até {CENA_MAX_W}×{CENA_MAX_H}px (máx. {CENA_MAX_MB} MB)"
        )
        self._atualizar_geometria()

    def definir_imagem(self, caminho: str):
        pix = QPixmap(caminho)
        if pix.isNull():
            self._mostrar_vazio()
            return
        self.pixmap_original = pix
        self.lbl_conteudo.setWordWrap(False)
        self.lbl_conteudo.setText("")
        self._atualizar_geometria()

    def _atualizar_geometria(self):
        avail_w = max(self.width() - 8, 220)
        avail_h = max(self.height() - 8, 200)

        if self.pixmap_original is None or self.pixmap_original.isNull():
            self.moldura.setFixedSize(avail_w, avail_h)
            return

        img_w = self.pixmap_original.width()
        img_h = self.pixmap_original.height()
        ratio = img_w / max(img_h, 1)

        max_inner_w = max(avail_w - 12, 120)
        max_inner_h = max(avail_h - 12, 120)

        if max_inner_w / max(max_inner_h, 1) > ratio:
            alvo_h = max_inner_h
            alvo_w = max(1, int(round(alvo_h * ratio)))
        else:
            alvo_w = max_inner_w
            alvo_h = max(1, int(round(alvo_w / ratio)))

        pix_redim = self.pixmap_original.scaled(
            alvo_w, alvo_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_conteudo.setFixedSize(pix_redim.size())
        self.lbl_conteudo.setPixmap(pix_redim)
        self.moldura.setFixedSize(pix_redim.width() + 12, pix_redim.height() + 12)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._atualizar_geometria()


# ---------------------------------------------------------------------------
# Card de país previsto na faixa inferior (bandeira + nome + % de certeza)
# ---------------------------------------------------------------------------

class CardPaisResultado(QFrame):
    CARD_W = 186
    CARD_H = 128

    def __init__(self, pais: str | None = None, pct: float | None = None, destaque: bool = False, parent=None):
        super().__init__(parent)
        self.pais = pais
        self.pct = pct
        self.destaque = destaque
        self.paleta = TEMAS["escuro"]

        self.setFixedSize(self.CARD_W, self.CARD_H)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_bandeira = QLabel()
        self.lbl_bandeira.setFixedSize(88, 55)
        self.lbl_bandeira.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_bandeira, alignment=Qt.AlignmentFlag.AlignCenter)

        self.lbl_nome = QLabel()
        self.lbl_nome.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_nome.setWordWrap(False)
        layout.addWidget(self.lbl_nome)

        self.barra = QProgressBar()
        self.barra.setRange(0, 1000)
        self.barra.setTextVisible(False)
        self.barra.setFixedHeight(6)
        layout.addWidget(self.barra)

        self.lbl_pct = QLabel()
        self.lbl_pct.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_pct)

        if pais is not None and pct is not None:
            caminho_band = os.path.join(PASTA_BANDEIRAS, f"{slug_pais(pais)}.png")
            if os.path.exists(caminho_band):
                pix = QPixmap(caminho_band).scaled(
                    88, 55, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                self.lbl_bandeira.setPixmap(pix)

            nome_curto = pais if len(pais) <= 21 else pais[:19] + "…"
            self.lbl_nome.setText(nome_curto)
            self.lbl_nome.setToolTip(pais)
            self.barra.setValue(int(round(pct * 10)))
            self.lbl_pct.setText(f"{pct:.1f}%")
        else:
            self.lbl_bandeira.hide()
            self.lbl_nome.hide()
            self.barra.hide()
            self.lbl_pct.hide()

        self._atualizar_estilo()

    def aplicar_tema(self, paleta: dict):
        self.paleta = paleta
        self._atualizar_estilo()

    def _atualizar_estilo(self):
        p = self.paleta
        borda = f"2px solid {p['accent']}" if self.destaque else f"1px solid {p['border']}"
        self.setStyleSheet(
            f"CardPaisResultado {{ background-color: {p['surface']}; border: {borda}; border-radius: 10px; }}"
        )
        self.lbl_bandeira.setStyleSheet("QLabel { background: transparent; border: none; }")
        self.lbl_nome.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {p['text']}; font-size: 12px; font-weight: 700; }}"
        )
        self.lbl_pct.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {p['text_muted']}; font-size: 12px; font-weight: 600; }}"
        )
        self.barra.setStyleSheet(
            f"QProgressBar {{ background-color: {p['bg']}; border: none; border-radius: 3px; }}"
            f"QProgressBar::chunk {{ background-color: {p['accent']}; border-radius: 3px; }}"
        )


# ---------------------------------------------------------------------------
# Botão ON/OFF independente para alternar o tema (claro / escuro)
# ---------------------------------------------------------------------------

class BotaoTemaToggle(QPushButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(True)  # True = Tema Escuro ON
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        escuro = self.isChecked()
        p = TEMAS["escuro" if escuro else "claro"]

        rect = self.rect().adjusted(2, 2, -2, -2)
        bg_color = QColor(p["surface_hover"] if self.underMouse() else "transparent")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(rect, 10, 10)

        painter.setPen(QColor(p["text"]))
        font = QFont(self.font())
        font.setPointSize(10)
        painter.setFont(font)
        texto = "Tema Escuro" if escuro else "Tema Claro"
        painter.drawText(rect.adjusted(14, 0, -56, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, texto)

        sw_w, sw_h = 38, 20
        sw_x = rect.right() - sw_w - 10
        sw_y = rect.center().y() - sw_h // 2

        track_color = QColor("#3b82f6") if escuro else QColor("#9ca3af")
        painter.setBrush(track_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(sw_x, sw_y, sw_w, sw_h, sw_h / 2, sw_h / 2)

        knob_d = 14
        knob_x = sw_x + sw_w - knob_d - 3 if escuro else sw_x + 3
        knob_y = sw_y + 3
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(knob_x, knob_y, knob_d, knob_d)
        painter.end()


# ---------------------------------------------------------------------------
# Janela Principal
# ---------------------------------------------------------------------------

class JanelaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GeoGuessr Country Finder")
        self.resize(1280, 760)
        self.setMinimumSize(940, 600)

        self.tema_escuro = True
        self.tela_ativa = "principal"  # "principal" | "paises"
        self.caminho_imagem_atual: str | None = None
        self._arquivo_temp_paste: str | None = None
        self.cards_resultado: list[CardPaisResultado] = []

        self.geo = GeolocalizadorStreetCLIP()
        self.worker: WorkerGeolocalizacao | None = None

        self._montar_ui()
        self._configurar_atalhos()
        self._aplicar_tema()
        self._atualizar_destaque_sidebar()

    # ---------------------- Atalho Ctrl+V ----------------------

    def _configurar_atalhos(self):
        self.atalho_colar = QShortcut(QKeySequence.StandardKey.Paste, self)
        self.atalho_colar.activated.connect(self._colar_imagem_clipboard)

    def _colar_imagem_clipboard(self):
        clipboard = QApplication.clipboard()
        mime = clipboard.mimeData()

        if mime is None:
            return

        # 1. Imagem direta na área de transferência (ex.: Win+Shift+S, PrintScreen, Copiar Imagem)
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
                    QMessageBox.warning(self, "Erro ao colar", "Não foi possível ler a imagem da área de transferência.")
                    return

                self._limpar_temp_anterior()
                self._arquivo_temp_paste = novo_tmp
                self._trocar_tela("principal")
                self._carregar_caminho_validado(novo_tmp, (w, h), origem="Ctrl+V")
                return

        # 2. Arquivo de imagem copiado no Explorer (Ctrl+C em um arquivo -> Ctrl+V)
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
                    else:
                        QMessageBox.warning(self, "Imagem inválida", msg)
                        return

        # 3. Caminho de arquivo colado como texto
        if mime.hasText():
            candidato = mime.text().strip().strip('"').strip("'")
            if os.path.isfile(candidato):
                ok, msg, dims = validar_imagem_cena(candidato)
                if ok:
                    self._limpar_temp_anterior()
                    self._trocar_tela("principal")
                    self._carregar_caminho_validado(candidato, dims, origem="Ctrl+V")
                    return
                else:
                    QMessageBox.warning(self, "Imagem inválida", msg)
                    return

        self.lbl_status_sb.setText("Nenhuma imagem encontrada na área de transferência (Ctrl+V).")

    def _limpar_temp_anterior(self):
        if self._arquivo_temp_paste and os.path.exists(self._arquivo_temp_paste):
            try:
                os.remove(self._arquivo_temp_paste)
            except OSError:
                pass
        self._arquivo_temp_paste = None

    def closeEvent(self, event):
        self._limpar_temp_anterior()
        super().closeEvent(event)

    # ---------------------- Construção da UI ----------------------

    def _montar_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout_geral = QHBoxLayout(central)
        layout_geral.setContentsMargins(0, 0, 0, 0)
        layout_geral.setSpacing(0)

        # Barra de opções à esquerda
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

        # Botão ON/OFF independente de tema
        self.btn_sb_tema = BotaoTemaToggle()
        self.btn_sb_tema.toggled.connect(self._alternar_tema)
        sb_layout.addWidget(self.btn_sb_tema)

        sb_layout.addStretch()

        self.lbl_status_sb = QLabel("Pronto. Use Ctrl+V ou Carregar Imagem.")
        self.lbl_status_sb.setWordWrap(True)
        sb_layout.addWidget(self.lbl_status_sb)

        layout_geral.addWidget(self.sidebar)

        # Área central
        self.stack = QStackedWidget()
        self.pagina_principal = self._criar_pagina_principal()
        self.pagina_paises = self._criar_pagina_paises()

        self.stack.addWidget(self.pagina_principal)
        self.stack.addWidget(self.pagina_paises)
        layout_geral.addWidget(self.stack, 1)

    def _criar_botao_sidebar(self, texto: str) -> QPushButton:
        btn = QPushButton(texto)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(40)
        return btn

    # ---------------------- Página 1: Principal ----------------------

    def _criar_pagina_principal(self) -> QWidget:
        pag = QWidget()
        layout = QVBoxLayout(pag)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)

        # Retângulo superior da imagem carregada
        self.area_imagem = AreaImagemCarregada()
        self.area_imagem.clicou_para_carregar.connect(self._selecionar_imagem_cena)
        layout.addWidget(self.area_imagem, 1)

        # Faixa intermediária: "O país é: ..." (esq.) | Alta Resolução + Iniciar Leitura (dir.)
        barra_meio = QHBoxLayout()
        barra_meio.setContentsMargins(2, 2, 2, 2)
        barra_meio.setSpacing(10)

        self.lbl_pais_prefixo = QLabel("O país é:")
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

        # Faixa inferior: cards com os países mais prováveis (bandeira + nome + %)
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
        self.scroll_res.setFixedHeight(148)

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

        self._popular_cards_vazios()
        return pag

    def _popular_cards_vazios(self, qtd: int = 5):
        self._limpar_cards_resultado()
        for _ in range(qtd):
            card = CardPaisResultado()
            self.cards_resultado.append(card)
            self.layout_res.addWidget(card)
        self._aplicar_tema_cards()

    def _limpar_cards_resultado(self):
        self.cards_resultado.clear()
        while self.layout_res.count():
            item = self.layout_res.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _rolar_resultados(self, delta: int):
        bar = self.scroll_res.horizontalScrollBar()
        bar.setValue(bar.value() + delta)

    # ---------------------- Página 2: Listar Países (4 por linha) ----------------------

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
        FLAG_W, FLAG_H = 192, 120

        for idx, pais in enumerate(PAISES_GEOGUESSR):
            linha = idx // 4
            coluna = idx % 4

            celula = QWidget()
            v = QVBoxLayout(celula)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(6)
            v.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

            moldura_band = QFrame()
            moldura_band.setFixedSize(FLAG_W + 8, FLAG_H + 8)
            vb = QVBoxLayout(moldura_band)
            vb.setContentsMargins(4, 4, 4, 4)
            vb.setAlignment(Qt.AlignmentFlag.AlignCenter)

            lbl_band = QLabel()
            lbl_band.setFixedSize(FLAG_W, FLAG_H)
            lbl_band.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caminho_band = os.path.join(PASTA_BANDEIRAS, f"{slug_pais(pais)}.png")
            if os.path.exists(caminho_band):
                pix = QPixmap(caminho_band).scaled(
                    FLAG_W, FLAG_H, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                lbl_band.setPixmap(pix)
            else:
                lbl_band.setText(pais)
            vb.addWidget(lbl_band)

            lbl_nome = QLabel(pais)
            lbl_nome.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_nome.setWordWrap(True)
            lbl_nome.setFixedWidth(FLAG_W + 12)

            v.addWidget(moldura_band)
            v.addWidget(lbl_nome)

            self.grid_paises.addWidget(celula, linha, coluna, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
            self.itens_paises_ui.append((moldura_band, lbl_nome))

        for c in range(4):
            self.grid_paises.setColumnStretch(c, 1)

        self.scroll_paises.setWidget(conteudo)
        layout.addWidget(self.scroll_paises, 1)
        return pag

    # ---------------------- Navegação e Tema ----------------------

    def _trocar_tela(self, destino: str):
        self.tela_ativa = destino
        if destino == "principal":
            self.stack.setCurrentWidget(self.pagina_principal)
        elif destino == "paises":
            self.stack.setCurrentWidget(self.pagina_paises)
        self._atualizar_destaque_sidebar()

    def _acao_sidebar_carregar(self):
        estava_em_outra = self.tela_ativa != "principal"
        self._trocar_tela("principal")
        if not estava_em_outra or not self.caminho_imagem_atual:
            self._selecionar_imagem_cena()

    def _alternar_tema(self, escuro: bool):
        self.tema_escuro = bool(escuro)
        self._aplicar_tema()

    def _aplicar_tema(self):
        p = TEMAS["escuro" if self.tema_escuro else "claro"]

        self.setStyleSheet(
            f"""
            QMainWindow, QWidget {{
                background-color: {p['bg']};
                color: {p['text']};
                font-family: "Segoe UI", sans-serif;
            }}
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QScrollBar:vertical, QScrollBar:horizontal {{
                background: {p['bg']};
                width: 10px;
                height: 10px;
                margin: 0px;
            }}
            QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
                background: {p['border']};
                border-radius: 5px;
                min-width: 24px;
                min-height: 24px;
            }}
            QScrollBar::add-line, QScrollBar::sub-line {{
                width: 0px;
                height: 0px;
            }}
            QScrollBar::add-page, QScrollBar::sub-page {{
                background: transparent;
            }}
            """
        )

        self.sidebar.setStyleSheet(
            f"#SidebarFrame {{ background-color: {p['sidebar']}; border-right: 1px solid {p['border']}; }}"
        )
        self.lbl_app_titulo.setStyleSheet(
            f"QLabel {{ background: transparent; color: {p['text']}; font-size: 18px; font-weight: 700; padding: 4px 10px 10px 10px; }}"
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

        self.btn_fullscreen.setStyleSheet(
            f"QPushButton {{ background-color: {p['surface']}; color: {p['text']}; "
            f"border: 1px solid {p['border']}; border-radius: 8px; padding: 0 14px; font-weight: 600; }}"
            f"QPushButton:hover {{ background-color: {p['surface_hover']}; }}"
            f"QPushButton:disabled {{ color: {p['text_muted']}; }}"
        )
        self.btn_iniciar_meio.setStyleSheet(
            f"QPushButton {{ background-color: {p['accent']}; color: #ffffff; "
            f"border: none; border-radius: 8px; padding: 0 16px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: #2563eb; }}"
            f"QPushButton:disabled {{ background-color: {p['surface']}; color: {p['text_muted']}; border: 1px solid {p['border']}; }}"
        )

        estilo_seta = (
            f"QPushButton {{ background-color: {p['surface']}; color: {p['text']}; "
            f"border: 1px solid {p['border']}; border-radius: 8px; font-size: 22px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: {p['surface_hover']}; }}"
        )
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

    def _aplicar_tema_cards(self):
        p = TEMAS["escuro" if self.tema_escuro else "claro"]
        for card in self.cards_resultado:
            card.aplicar_tema(p)

    def _atualizar_destaque_sidebar(self):
        p = TEMAS["escuro" if self.tema_escuro else "claro"]
        mapa = [
            (self.btn_sb_carregar, self.tela_ativa == "principal"),
            (self.btn_sb_colar, False),
            (self.btn_sb_ler, False),
            (self.btn_sb_paises, self.tela_ativa == "paises"),
        ]
        for btn, ativo in mapa:
            bg = p["active_pill"] if ativo else "transparent"
            peso = "700" if ativo else "500"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {bg}; color: {p['text']}; border: none; "
                f"border-radius: 10px; text-align: left; padding-left: 14px; font-size: 13px; font-weight: {peso}; }}"
                f"QPushButton:hover {{ background-color: {p['surface_hover']}; }}"
            )

    # ---------------------- Ações Principais ----------------------

    def _selecionar_imagem_cena(self):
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

    def _carregar_caminho_validado(self, caminho: str, dims: tuple[int, int] | None, origem: str):
        self.caminho_imagem_atual = caminho
        self.area_imagem.definir_imagem(caminho)
        self.btn_fullscreen.setEnabled(True)
        self.btn_iniciar_meio.setEnabled(True)
        self.lbl_pais_resultado.setText("—  (clique em \"Iniciar Leitura\")")
        self._popular_cards_vazios()
        dim_txt = f"{dims[0]}×{dims[1]}px" if dims else ""
        self.lbl_status_sb.setText(f"Imagem carregada via {origem} ({dim_txt}).")

    def _abrir_fullscreen(self):
        if not self.caminho_imagem_atual:
            return
        dlg = DialogoImagemAltaRes(self.caminho_imagem_atual, self.tema_escuro, self)
        dlg.exec()

    def _iniciar_leitura(self):
        if self.tela_ativa != "principal":
            self._trocar_tela("principal")

        if not self.caminho_imagem_atual:
            QMessageBox.information(
                self, "Nenhuma imagem", "Carregue uma imagem ou pressione Ctrl+V antes de iniciar a leitura."
            )
            return

        if self.worker is not None and self.worker.isRunning():
            return

        self._definir_ocupado(True, "Iniciando leitura...")
        self.lbl_pais_resultado.setText("Analisando...")

        self.worker = WorkerGeolocalizacao(self.geo, self.caminho_imagem_atual)
        self.worker.status_atualizado.connect(self.lbl_status_sb.setText)
        self.worker.concluido.connect(self._ao_concluir_leitura)
        self.worker.erro.connect(self._ao_erro_leitura)
        self.worker.start()

    def _ao_concluir_leitura(self, resultado: dict):
        paises = resultado.get("paises", [])
        tempo = resultado.get("tempo_s", 0)
        self._definir_ocupado(False, f"Leitura concluída em {tempo}s.")

        if paises:
            top_texto = "   |   ".join(f"{nome} ({pct:.1f}%)" for nome, pct in paises[:4])
            self.lbl_pais_resultado.setText(top_texto)

            self._limpar_cards_resultado()
            for i, (nome, pct) in enumerate(paises):
                card = CardPaisResultado(pais=nome, pct=pct, destaque=(i == 0))
                self.cards_resultado.append(card)
                self.layout_res.addWidget(card)
            self._aplicar_tema_cards()
        else:
            self.lbl_pais_resultado.setText("Nenhum país identificado")
            self._popular_cards_vazios()

    def _ao_erro_leitura(self, msg: str):
        self._definir_ocupado(False, "Erro na leitura.")
        self.lbl_pais_resultado.setText("Erro durante a análise.")
        QMessageBox.critical(self, "Erro na leitura", msg)

    def _definir_ocupado(self, ocupado: bool, status: str):
        self.lbl_status_sb.setText(status)
        self.btn_sb_ler.setEnabled(not ocupado)
        self.btn_iniciar_meio.setEnabled((not ocupado) and bool(self.caminho_imagem_atual))
        self.btn_sb_carregar.setEnabled(not ocupado)
        self.btn_sb_colar.setEnabled(not ocupado)


def main():
    app = QApplication(sys.argv)
    janela = JanelaPrincipal()
    janela.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
