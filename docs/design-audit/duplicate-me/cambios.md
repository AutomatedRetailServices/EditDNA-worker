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
