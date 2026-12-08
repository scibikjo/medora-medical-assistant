# Medora – Medizinischer Wegweiser

Streamlit-App mit lokaler MedGemma-Bildbeschreibung (Ollama) und Suche nach Praxen, Kliniken und Krankenhäusern aus OpenStreetMap.

## Lokal starten

1. Python 3.10 oder neuer installieren.
2. Im Projektordner eine virtuelle Umgebung anlegen und Abhängigkeiten installieren:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. MedGemma einmalig lokal laden:

   ```powershell
   ollama pull medgemma:4b
   ```

   Der Download benötigt rund 3,3 GB Speicherplatz.

4. App starten. Es werden keine API-Schlüssel oder Cloud-Endpunkte benötigt. Ollama muss während der Bildanalyse laufen.

Die Bildanalyse läuft über die lokale Ollama-API unter `http://127.0.0.1:11434`. Wenn die App öffentlich über einen Tunnel erreichbar ist, wird ein hochgeladenes Bild zuerst über das Internet zum Streamlit-Server auf diesem PC übertragen und erst dort lokal verarbeitet. Lade keine echten Gesundheitsbilder oder identifizierenden Bilder hoch. Für die Suche nach Anlaufstellen wird der eingegebene Ort an Nominatim und Overpass/OpenStreetMap gesendet; nutze nach Möglichkeit nur Stadt oder Postleitzahl. Das erste Modell-Laden kann auf CPU mehrere Minuten dauern.

Die Orts- und Einrichtungsdaten kommen von Nominatim und Overpass/OpenStreetMap. Öffnungszeiten, Vollständigkeit und Aktualität werden nicht garantiert. Die Anzeige ersetzt keine medizinische Beratung. Bei Lebensgefahr in Deutschland 112, bei dringenden nicht lebensbedrohlichen Beschwerden außerhalb der Sprechzeiten 116117.

## Tests ausführen

Im Projektordner:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
