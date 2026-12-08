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

Lokal läuft die Bildbeschreibung über die Ollama-API unter `http://127.0.0.1:11434` mit MedGemma. Die öffentliche Streamlit-Version verwendet BLIP für eine allgemeine Bildbeschreibung und Helsinki-NLP/OPUS-MT zur Übersetzung ins Deutsche. Beide Modelle sind nicht medizinisch trainiert, können sich irren und stellen keine Diagnose. Optionale Angaben zu Frage, Dauer und Begleitbeschwerden erscheinen getrennt als eigene Notizen und werden nicht vom Bildmodell ausgewertet. Vor dem Freischalten von Bild und Eingabefeldern wird darauf hingewiesen, dass Bild und Angaben an den Streamlit-Cloud-Server übertragen werden. Lade dort keine echten Gesundheitsbilder oder persönlichen Daten hoch. Beim ersten Bild werden beide Modelle geladen; das kann einige Minuten dauern und benötigt mehr Cloud-Speicher als die vorherige Version. Für die Suche nach Anlaufstellen wird der eingegebene Ort an Nominatim und Overpass/OpenStreetMap gesendet; nutze nach Möglichkeit nur Stadt oder Postleitzahl. Für die lokale Version benötigt Ollama weiterhin das Modell `medgemma:4b`.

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
