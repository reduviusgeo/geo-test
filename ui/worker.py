import logging
import time
from typing import Any
from PIL import UnidentifiedImageError
from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class WorkerAnalise(QThread):
    """Thread em segundo plano para executar StreetCLIP e SigLIP sem travar a interface.

    Attributes:
        status_atualizado: Sinal emitido com mensagens curtas de progresso.
        concluido: Sinal emitido ao término com `resultado` e instância `motor`.
        erro: Sinal emitido com mensagem amigável e segura em caso de falha.
    """

    status_atualizado = Signal(str)
    concluido = Signal(dict)
    erro = Signal(str)

    def __init__(self, motor: Any, caminho_imagem: str, priorizar_microestados: bool = False) -> None:
        """Inicializa o worker com a instância opcional do motor e o arquivo alvo.

        Args:
            motor: Instância reutilizável de `MotorGeoMeta` ou None para criação sob demanda.
            caminho_imagem: Caminho do arquivo de imagem a ser analisado.
            priorizar_microestados: Quando True, mantém peso igual para microestados e ilhas raras.
        """
        super().__init__()
        self.motor = motor
        self.caminho_imagem = caminho_imagem
        self.priorizar_microestados = priorizar_microestados

    def run(self) -> None:
        """Executa o carregamento preguiçoso do motor híbrido e analisa a imagem offline."""
        try:
            t0 = time.time()
            if self.motor is None:
                self.status_atualizado.emit("Inicializando motor de análise...")
                from motor import MotorGeoMeta

                self.motor = MotorGeoMeta()

            if not self.motor.esta_carregado():
                self.motor.carregar(callback_status=self.status_atualizado.emit)

            resultado = self.motor.analisar_imagem(
                self.caminho_imagem,
                top_k=8,
                usar_vlm=False,
                priorizar_microestados=self.priorizar_microestados,
                callback_status=self.status_atualizado.emit,
            )
            resultado.tempo_s = round(time.time() - t0, 1)

            self.concluido.emit({
                "resultado": resultado,
                "motor": self.motor,
            })
        except (UnidentifiedImageError, OSError) as exc:
            logger.exception("Erro ao abrir imagem para análise: %s", exc)
            self.erro.emit("Não foi possível ler o arquivo de imagem selecionado.")
        except Exception as exc:
            logger.exception("Falha inesperada durante análise da imagem: %s", exc)
            self.erro.emit(
                "Não foi possível concluir a análise da imagem. "
                "Verifique o log técnico para mais detalhes."
            )
