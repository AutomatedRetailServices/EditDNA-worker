# Match: videos que habla + B-roll, y sugerencias al escribir (PO "ambos", 12 dic 2026)

Figma (rXfUuJQgwZIZJTuONvU1Z7): 3236:121 y 3241:121, marcados APROBADO 12 dic.

## Varios videos (3236:121)
- Abajo de la caja: «🎙 + Hablando» (galería, hasta 10 videos, en su orden), «🎞 + B-roll» (fotos o videos, hasta 10,
  selector de Fotos del iPhone) y «+ Referencia».
- Cada cosa es una tarjeta 102×64 (miniatura, "Video 1 / Foto 1", duración, ×) con su etiqueta: azul «🎙 Hablando» o
  gris «🎞 B-roll». Tocar la etiqueta la cambia (una foto siempre es B-roll).
- Consejo arriba mientras agrega: «Agrega tus videos hablando y tu B-roll».
- Al enviar: un solo proyecto = los videos hablando unidos (en su orden) + el B-roll encima. Lo pone el motor de
  B-roll que ya está en vivo (broll_overlay.py): sobre la frase que le corresponde, sin orden fijo (Selly decide).
  Sin video hablando no se puede enviar («Agrega un video donde hablas con + Hablando»).
- Sin cambios en el servidor (el corte ya acepta varias fuentes con clip_type primary / broll).
- Después del primer corte sigue igual: un video nuevo pregunta "editar este nuevo" o "agregarlo a mi video".

## Sugerencias al escribir (3241:121)
- Al tocar para escribir, con la caja vacía y antes de empezar el chat: «Prueba:» y 2 sugerencias transparentes
  (🎬 Edita mi video como esta referencia… / 👯 Duplícame: dos de mí en el mismo cuarto…). Tocar una la escribe en la
  caja y se puede cambiar. Desaparecen al escribir. Sin "Make an ad" ni Clean Cut (pedido de la PO).

## Pruebas
CutSellUnitTests/MatchSourcesTests.swift (orden y etiquetas que van al corte, títulos, foto siempre B-roll, cuándo
salen las sugerencias). iOS commits 6aaed854, 288d82b0, 66d52c88. CI iPhone 49048840050 verde (todas las pruebas, incluidas las 6 nuevas).
