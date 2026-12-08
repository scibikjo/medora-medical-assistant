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

4. Ollama starten und anschließend im Projektordner die App ausführen:

   ```powershell
   streamlit run app.py
   ```

   Es werden lokal keine API-Schlüssel oder Cloud-Endpunkte benötigt. Ollama muss während der Bildanalyse laufen.

Die Bildanalyse läuft lokal über die Ollama-API unter `http://127.0.0.1:11434`. Die öffentliche Streamlit-Version erkennt die Cloud-Adresse, sperrt dort den Bild-Upload für diese Funktion und verweist auf die zweite Bilddemo. `127.0.0.1` in Streamlit Community Cloud zeigt auf den Cloud-Server, nicht auf deinen PC; MedGemma funktioniert dort erst mit einem separat erreichbaren Ollama-Dienst. Die kostenlose Streamlit-Bereitstellung hostet die App, aber nicht automatisch dein heruntergeladenes MedGemma-Modell. Ein öffentlicher Tunnel zum PC ist temporär und setzt voraus, dass der PC eingeschaltet und abgesichert ist. Lade keine echten Gesundheitsbilder oder identifizierenden Bilder in eine öffentliche App hoch. Für die Suche nach Anlaufstellen wird der eingegebene Ort an Nominatim und Overpass/OpenStreetMap gesendet; nutze nach Möglichkeit nur Stadt oder Postleitzahl. Das erste Modell-Laden kann auf CPU mehrere Minuten dauern.

Die Orts- und Einrichtungsdaten kommen von Nominatim und Overpass/OpenStreetMap. Öffnungszeiten, Vollständigkeit und Aktualität werden nicht garantiert. Die Anzeige ersetzt keine medizinische Beratung. Bei Lebensgefahr in Deutschland 112, bei dringenden nicht lebensbedrohlichen Beschwerden außerhalb der Sprechzeiten 116117.

## Zweite Variante: Teachable-Machine-Demo

Die getrennte Streamlit-App `teachable/app.py` zeigt die Bildklasse des trainierten Teachable-Machine-Modells. Sie ist eine Technik-Demo und keine medizinische Diagnose. Das TensorFlow-SavedModel samt `labels.txt` liegt in `models/teachable_machine/`.

Abhängigkeiten installieren und die zweite Variante starten:

```powershell
python -m pip install -r teachable/requirements.txt
streamlit run teachable/app.py
```

Für die TensorFlow-Variante wird Python 3.12 benötigt. Auf diesem Windows-PC blockiert die Anwendungssteuerung derzeit die TensorFlow-Laufzeit-DLL; die erste Medora-Variante ist davon nicht betroffen. In Streamlit Community Cloud liegt der Einstiegspunkt unter `teachable/app.py`; die passenden Pakete werden aus `teachable/requirements.txt` installiert.

Ohne Modell-Dateien startet die App mit einer klaren Meldung und deaktivierter Klassifikation. Verwende keine Trainingsklassen, die Entwarnung wie „gesund“ oder „alles gut“ versprechen.

## Tests ausführen

Im Projektordner:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
