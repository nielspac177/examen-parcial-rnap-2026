"""Configuración de pytest a nivel de repositorio.

Añade la raíz del proyecto al ``sys.path`` para que ``import common`` y los
``import`` relativos a cada pregunta funcionen al ejecutar ``pytest`` desde
cualquier carpeta, sin necesidad de instalar el paquete.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
