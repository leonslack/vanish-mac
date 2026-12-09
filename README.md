# vanish-mac

Haz un gesto frente a la cámara y desapareces de la videollamada. Repite el mismo gesto para reaparecer:

| Gesto | Efecto |
|---|---|
| **V** con los dedos (medio segundo) | Te disuelves en manchas |
| **Índice y medio juntos en la frente** (1 segundo) | Teletransportación: líneas de velocidad, parpadeo, destello y sonido |
| **Palmas juntas frente al pecho** (medio segundo) | Te deshaces en cuervos que salen volando sobre un tinte rojo; al volver, los cuervos te rearman |

Mientras estás invisible se muestra el fondo capturado al inicio, así también desaparece tu sombra. Si tu sombra no se ve en la pared, `python vanish.py --live-room` mantiene el resto de la habitación en vivo y solo te borra a ti.

## Instalación (una sola vez, en la Mac)

1. Instala [OBS Studio](https://obsproject.com/) (30 o superior). Ábrelo, pulsa **Start Virtual Camera**, acepta el permiso de la extensión de sistema, pulsa **Stop Virtual Camera** y cierra OBS. Esto solo registra la cámara virtual; OBS no tiene que estar abierto después.
2. En esta carpeta:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Uso

```bash
source .venv/bin/activate
python vanish.py              # usa --camera 1 si la 0 es tu iPhone (Continuity Camera)
```

1. La primera vez macOS pide permiso de cámara para la Terminal. Si no lo pide o lo niegas: Ajustes del Sistema → Privacidad y seguridad → Cámara.
2. **Sal del cuadro 4 segundos** mientras se captura el fondo vacío.
3. En Meet: Configuración → Video → **OBS Virtual Camera**. Si no aparece, reinicia el navegador.
4. Haz uno de los gestos para desaparecer. Baja las manos y repítelo para volver.

Teclas en la ventana de vista previa (sirven para probar los efectos sin hacer el gesto): `v` disolver, `g` teletransporte, `i` cuervos, `b` recapturar el fondo, `q` salir.

**Sonido propio para el teletransporte:** pon un archivo `teleport.mp3` en esta carpeta y se usará en lugar del sonido generado. Recórtalo para que empiece sin silencio, si no sonará tarde.

La primera vez se descargan tres modelos pequeños de MediaPipe (manos, cara y silueta).

**Consejos:** no muevas la cámara y evita cambios de luz después de capturar el fondo, porque mientras estás "invisible" se muestra ese fondo (si la luz del sol cambia, se notará el salto). Si cambia algo, pulsa `b`.

Pruebas: `pip install pytest && pytest`
