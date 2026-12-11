# Duplícate con Selly (propuesta 10 dic 2026, espera OK de diseño)

Pedido de la PO: el split screen se une en un solo video y las partes no se pueden editar. Idea de la PO: foto del cuarto + cada grabación recortada (como green screen) encima, ajustable con los dedos; y que lo arme Selly en Match.

Decisión de la PO (10 dic): entra directo por Selly (Match). El Split lado a lado de hoy se queda como está.

- Figma:
  - "Duplícate con Selly · 1 en Match" (3234:121, página Diseño nuevo 2 dic): video crudo + referencia (o solo pedirlo) + consejo "teléfono quieto · 2 s del cuarto vacío al inicio".
  - "Duplícate con Selly · 2 editor" (3234:219, página Componentes): copias en el mismo cuarto; tocar una copia = moverla/acercarla/girarla; panel "Your copies": Copy 1/2, Sound + Mute, Starts −/+ 0.1 s, cambiar foto del cuarto, Reset, Done; botón "Copies" en la barra.
  - Marcadas "YA NO SE USA": Split v3 editor (3233:2) y Split v3 regrabar (3233:84).
- Plan: (1) editor por capas (foto del cuarto + recortes por copia, en vivo; export en el iPhone); (2) Selly arma el proyecto desde el crudo (separa papeles por quién habla, quita tomas malas, toma el cuarto vacío del inicio, posiciones de la referencia).
- Costo: Selly ~1–3 ¢ por uso (como Match); recorte y armado en el iPhone $0.

## Construido (10 dic, aprobado por la PO)

- iOS (commits 1c9d87f4, 0df7a19a): `CopiesEngine.swift` (CopiesScene: el cuarto + cada copia recortada; la que habla sale del video, las otras de su loop "escuchando"), `CopiesPanel.swift` (panel "Your copies" + tocar una copia para moverla), botón "Copies" en la barra, consejo en Match. Vista previa y export en el iPhone ($0).
- Servidor (feat/match-v1 4a2caec4, NO desplegado): `duplicate_me.py` — "duplicate me / duplícame" en Match: Selly dice qué personaje dice cada línea (~1 ¢), foto del cuarto del inicio del video, loop de cada personaje en su pausa más larga, copias lado a lado. Links firmados de los loops en `main.py`. Pruebas `tests/test_cutsell_duplicate_me.py`.
- Cambio frente a Figma: "Starts −/+" no se puso (en Duplícate habla una copia a la vez; no hay nada que sincronizar). Avisado a la PO.
- Pendiente: posiciones copiadas de la referencia (hoy lado a lado); el color/filtro no se aplica a las copias que escuchan.

## 11 dic: la técnica en general (PO: "es la técnica de poner la misma persona 2 veces en el mismo espacio")

- Ya no solo diálogo. Dos modos que Selly elige mirando cuadros de su video + sus líneas (una llamada de Claude con imágenes, ~1–2 ¢):
  - **dialogue**: cada línea a su copia; las otras en bucle de un momento callado.
  - **together** (ej. antes/después del video de referencia de la PO): la toma principal es la edición (con el sonido); la otra copia repite su toma en bucle (hasta 20 s).
- El cuarto es la toma principal misma (sin foto del cuarto vacío): las otras copias se pegan recortadas donde ella estaba parada. Se pueden mover con los dedos; la copia principal se queda (es el cuarto). Opción de usar una foto del cuarto desde el panel.
- Servidor feat/match-v1 1648f2e0 (11 pruebas de Duplícate + 500 relacionadas pasan). iOS: `GreenScreenLook.Source.mainVideo`, `copyIsFixed`, panel sin cajas cuando el cuarto es el video.
- Las pantallas de Figma aprobadas no cambian.
