# Mascota v1 (PO 19 dic 2026)

Fuente: 10 videos de Higgsfield de la PO (fondo verde). Proceso: key de verde + despill, escala y posición iguales
en todos (mascota y carrito en x 216–838, y 722–1314 de 1080×2340), sombra suave en el piso, fondo azul CutSell →
blanco sin íconos. Archivos solo en R2 (assets/design/v1/), nunca en el repo.

| Archivo | Qué hace | Cuándo sale |
|---|---|---|
| mascot_v1_07_idle | parado, parpadea | loop de Home |
| mascot_v1_01_idle_alt | parado, se mueve un poco | cada 25 s en espera; loop de la pestaña Selly |
| mascot_v1_05_wave | saluda | vuelve en < 10 min |
| mascot_v1_03_enter | entra con el carrito, se asoma | primera vez; vuelve después de 1 día (de día) |
| mascot_v1_02_night_wake_a / 08_night_wake_b | acostada con el teléfono, se levanta | vuelve después de un rato (día o noche), se turnan por día |
| mascot_v1_09_joy | salta | toque; exportó |
| mascot_v1_04_cart_jump | se mete al carrito | toque |
| mascot_v1_06_selfie | selfie con producto | toque |
| mascot_v1_10_ready | mira el teléfono, se alegra | video listo |

Código: mobile/ios/CutSell/MascotDirector.swift (lógica pura + MascotStage); pruebas: MascotDirectorTests.swift.
