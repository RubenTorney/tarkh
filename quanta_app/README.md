# Quanta pour Android

Quanta charge des modèles GGUF sur le téléphone avec son moteur llama.cpp embarqué. Le même chat peut se connecter à un serveur avec une API OpenAI compatible, par exemple llama-server, Ollama ou un moteur Inkling lancé sur le réseau local.

## Démarrer sur le téléphone

1. Ouvrez le sélecteur de modèles en haut du chat, puis **On this phone**.
2. Touchez **Import GGUF files** et sélectionnez un modèle instruct. Pour un modèle fractionné, sélectionnez toutes les parties ensemble. Pour la vision, sélectionnez aussi le `mmproj*.gguf` compatible.
3. Une fois le modèle chargé, touchez **Open chat**. Les modèles importés restent disponibles dans la bibliothèque. Le menu d’un modèle permet de choisir un autre projecteur ou de le charger en texte seul.

L’interface démarre en anglais. **Settings** permet de choisir **Français** et de basculer entre les thèmes système, clair et sombre.

Dans **Models and engine**, **Phone memory** affiche la RAM disponible signalée par Android. Après chargement, la mémoire du processus est affichée en PSS, ou en RSS si Android fournit seulement cette mesure. **Free model memory** arrête le moteur et permet à Android de récupérer sa mémoire. Le moteur sélectionne le binaire ARM optimisé quand le processeur expose DotProd, i8mm et FP16 vectoriel.

L’import copie les fichiers dans le stockage privé de Quanta pour que le moteur puisse les lire directement. Il faut prévoir l’espace disque de la copie. Pour un premier essai, un modèle quantifié de moins de 1 Gio et un contexte de 4 096 tokens sont un point de départ. **Load settings** permet de régler séparément jusqu’à 16 threads de préremplissage et de décodage. Le préremplissage en mode **Auto** tient compte du nombre de processeurs qu’Android expose au processus. Pour le fichier Inkling-2-Mini-Mobile-K7-Chat.gguf, Quanta laisse au moins un cœur autorisé disponible dès que le téléphone en expose plusieurs. Chaque phase utilise le nombre demandé dans cette limite. Lorsque les fréquences maximales sont lisibles, elle sélectionne les cœurs les plus rapides pour chaque phase. Le préfill et le décodage d’une même réponse se succèdent et peuvent réutiliser les mêmes cœurs.

## Chat et pièces jointes

- Les réponses s’affichent en flux. Le panneau **Raisonnement** apparaît lorsque le moteur le renvoie. On peut interrompre la génération, copier du texte et reprendre une discussion enregistrée localement.
- Le micro insère la dictée dans le brouillon, dans la langue du téléphone. La reconnaissance s’effectue sur l’appareil avec le service de dictée locale d’Android 12 ou ultérieur. Le message reste modifiable avant l’envoi.
- **Attach** ouvre la galerie, l’appareil photo et le sélecteur de documents. Avec un modèle visuel, les images sont passées directement au moteur.
- Les fichiers texte UTF-8, Markdown, CSV, JSON et formats similaires sont transmis comme texte. Android extrait aussi le texte des DOCX et, à partir d’Android 15, des PDF avec une couche texte. Un PDF scanné peut être joint sous forme d’image avec un modèle visuel.
- Les pièces jointes sont limitées à 8 Mio chacune et 24 Mio par message. La fenêtre de contexte du modèle détermine la quantité de texte qu’il peut traiter.
- Les réglages couvrent la taille de réponse, la température, top-p, la consigne système, Think et l’effort. L’effet des réglages de raisonnement dépend du modèle et du moteur.
- Les statistiques affichent le délai jusqu’au premier token, le débit de décodage et le temps de préremplissage fourni par le moteur. Elles signalent une réponse visible retardée par le raisonnement ainsi que le nombre de tokens repris du cache lorsque le moteur le renvoie.
- **Models and engine → Keep chat cache** conserve jusqu’à 256 Mio de préfixes KV sur l’appareil. Quanta restaure le cache à la prochaine génération si la conversation, le modèle et sa configuration correspondent. En RAM, le moteur garde le slot actif et jusqu’à quatre points de reprise. **More options → Clear chat cache** efface les préfixes enregistrés et le cache chargé. Les messages restent dans l’historique.

## Utiliser le moteur Android depuis un PC en USB

Chargez un modèle, connectez le téléphone au PC et autorisez le débogage USB. Ouvrez **Models and engine → USB server**. Quanta y affiche la commande `adb -d forward` correspondant au port de la session et la clé à fournir au client. Une fois la commande exécutée sur le PC, les clients OpenAI utilisent l’adresse `http://127.0.0.1:8080/v1` et le modèle `quanta-local`.

```bash
read -rsp 'Quanta API key: ' QUANTA_USB_KEY
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $QUANTA_USB_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"quanta-local","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64}'
unset QUANTA_USB_KEY
adb -d forward --remove tcp:8080
```

Le serveur Android écoute sur la boucle locale. À chaque nouveau chargement, renouvelez le transfert avec le port et la clé affichés. Si le port 8080 est déjà utilisé sur le PC, remplacez le premier `tcp:8080` de la commande par `tcp:0`. ADB affiche le port libre attribué. Utilisez ce numéro dans l’URL de l’API et dans la commande de suppression.

## Mesurer le préremplissage et le décodage

Ouvrez **More options → Benchmark** avec le moteur embarqué ou un serveur llama.cpp connecté. Sélectionnez les longueurs d’entrée entre 128 et 32 768 tokens et le nombre de tokens à décoder. Chaque mesure repart avec un cache d’entrée vide et affiche les débits de préremplissage et de décodage séparément, en tokens/s. Si le serveur interrompt le décodage avant d’atteindre la cible, Quanta indique le nombre de tokens obtenus pour ce point. Les résultats peuvent être copiés en CSV.

Le contexte chargé doit accueillir l’entrée et les tokens générés. Pour mesurer 32 768 tokens d’entrée avec la sortie par défaut de 64 tokens, chargez un modèle qui accepte une fenêtre de 33 792 tokens ou plus. Quanta indique les points qui dépassent la fenêtre réellement chargée. **Load settings → KV cache format** propose FP16, Q8 et Q4. Q8 est le réglage initial des nouvelles installations. Q4 réserve moins de mémoire et utilise une précision moindre pour les clés et les valeurs.

## Se connecter à un autre moteur

Dans le sélecteur, choisissez **Server** et saisissez l’adresse de l’API, par exemple `http://127.0.0.1:8080/v1` pour Termux ou `https://machine.example/llm/v1` derrière un proxy. Quanta interroge `/v1/models` et laisse aussi saisir un identifiant manuellement. Hors de la boucle locale, une clé API est obligatoire. La clé reste en mémoire pour la session. Les réglages proposent les formats de raisonnement OpenAI et llama.cpp/Inkling pour les serveurs qui les acceptent.

## Construire et tester

La compilation Android requiert Flutter 3.50 ou ultérieur, le SDK Android, Java, le NDK 28.2.13676358, CMake, Ninja, Git, Python 3 et `patch`. Le moteur ARM64 reconstruit et vérifie l’arbre llama.cpp utilisé pour les quants Inkling-2-Mini de RTorney, puis applique les optimisations Quanta à une copie de cet arbre. La première compilation récupère les révisions épinglées. `QUANTA_LLAMA_SOURCE` permet de fournir un répertoire source compatible déjà disponible. L’APK cible Android 8 ou ultérieur sur ARM64 et utilise la signature de développement actuelle.

```bash
cd quanta_app
flutter pub get
flutter analyze
flutter test
flutter build apk --release --target-platform android-arm64
adb install -r build/app/outputs/flutter-apk/app-release.apk
```

Le chat Web reste disponible en mode serveur. Pour lancer un serveur externe avec les profils Inkling existants, voir `../bin/engine.sh`.
