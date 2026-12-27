# Riesgos de rechazo en App Store (27 dic 2026, revisión de código contra App Review Guidelines)

Bloquean (arreglar antes de mandar a la tienda):
1. Shop board, fotos desde el link de Amazon (AmazonLinkReader.swift, WKWebView) — 5.2.2, 5.2.1. **QUITADO 27 dic (4:33 pm, PO: "eliminemos lo del amazon link")**; el link de afiliado y #ad siguen en la pantalla de publicar.
2. Aviso de IA y política dicen que Claude no recibe imágenes, pero sí: cuadros del B-roll (broll_overlay.py), captura de "My idea" (shop_idea_routes.py), y Match (cerrado) — 5.1.2(i), 5.1.1(i). `product_tagging` también puede (según `photo_enabled`): falta comprobarlo en el servidor.
3. "Coming soon": Selly AI PRO en Home, Voiceover — 2.1(a). Match cerrado dentro de la app — 2.5.19.

Cuidado:
4. "My idea" replica exacto un board ajeno desde una captura — 5.2.1.
5. Vender planes: con compra dentro de la app (3.1.1). Hoy no hay ninguna compra.
6. Notas para el revisor: video de muestra, servidor encendido, funciones nuevas explicadas — 2.1(a), 2.3.1(a).
7. No parecerse a CutAI en nombre, ícono o marca — 4.1.

Bien: borrar cuenta, Sign in with Apple, permiso de IA antes de subir (falta corregir el texto), política y términos dentro de la app, permisos con explicación, sonidos CC0, #ad.
