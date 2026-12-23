"""French and English texts of the demo sites (shared, identical in both repositories).

The English sentence is the key. ``_`` returns it, or its French version when the reader chose
French. A sentence without a translation stays in English, and a test looks for those.
"""
import re

import streamlit as st

LANGUAGES = ["Français", "English"]


def french():
    return st.session_state.get("lang", LANGUAGES[0]) == LANGUAGES[0]


def choose_language():
    """The switch. A link can ask for a language: ?lang=en or ?lang=fr."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = LANGUAGES[1 if st.query_params.get("lang") == "en" else 0]
    st.radio("Langue / Language", LANGUAGES, key="lang", horizontal=True, label_visibility="collapsed")


def _(text):
    return FR.get(text, text) if french() else text


def choice_names():
    """How to show the choices of a radio button. The language is fixed when this is called."""
    names = FR if french() else {}
    return lambda choice: names.get(choice, choice)


def fill(text, **values):
    """Translate, then put the values in. French writes 0,5 and 50 %."""
    out = _(text).format(**values)
    if french():
        out = re.sub(r"(?<=\d)\.(?=\d)", ",", out)
        out = re.sub(r"(?<=\d)%", "\u00a0%", out)
    return out


FR = {
    # page and tabs
    "Hidden data in photos: Aya’s detectors": "Données cachées : les détecteurs d’Aya",
    "Hidden data in photos: Kaoutar’s detectors": "Données cachées : les détecteurs de Kaoutar",
    '<div class="note">Experimental detector, tested only on LSB replacement in grayscale 256×256 BOSSbase-style images. Messages are <b>not</b> encrypted: anyone with this app can read them.</div>':
        '<div class="note">Détecteur expérimental, testé seulement sur le remplacement du dernier bit (LSB), dans des images grises 256×256 comme celles de BOSSbase. Les messages ne sont <b>pas</b> chiffrés : toute personne qui utilise ce site peut les lire.</div>',
    "Try an example": "Essayer un exemple",
    "Where is it?": "Où est-ce caché ?",
    "Edited photo?": "Photo retouchée ?",
    "Hide": "Cacher",
    "Reveal": "Retrouver",
    "Analyze": "Analyser",
    "How it works": "Comment ça marche",
    "Report": "Résumé",
    # choices
    "Photo": "Photo",
    "Photographer": "Photographe",
    "Brick wall": "Mur de briques",
    "Gravel (hard case)": "Gravier (cas difficile)",
    "Coffee": "Café",
    "Cat": "Chat",
    "Small": "Petite",
    "Medium": "Moyenne",
    "Large": "Grande",
    "Hide nothing": "Ne rien cacher",
    # try an example
    "Pick a photo and a message size. The app hides **random data**, as in our experiments, then asks the detector about both versions.":
        "Choisissez une photo et une quantité. Le site cache des **données aléatoires**, comme dans nos expériences, puis demande au détecteur de juger les deux versions.",
    "Share of the pixels used": "Part des pixels utilisés",
    "Hide and detect": "Cacher et détecter",
    "Asking the detector…": "Le détecteur réfléchit…",
    "Original": "Originale",
    "With hidden data": "Avec données cachées",
    "{model} says": "Réponse du {model}",
    "cover": "propre",
    "stego": "données cachées",
    "Correct: message detected": "Correct : message détecté",
    "Wrong: message missed": "Erreur : message raté",
    "Wrong: false alarm": "Erreur : fausse alerte",
    "Correct: clean image": "Correct : image propre",
    "Score {score:+.2f}, threshold {thr:+.2f}": "Score {score:+.2f}, seuil {thr:+.2f}",
    "Chi-square p (near 1 = suspicious)": "Khi-deux p (proche de 1 = suspect)",
    "Download the image with hidden data": "Télécharger l’image avec les données",
    "Upload it in the Analyze tab here, or in the other track's demo.":
        "Vous pouvez l’envoyer dans l’onglet Analyser, ici ou sur l’autre site.",
    "These photos are not from BOSSbase, so mistakes are expected and shown as they are. The model was trained on full images (100 %): it often misses smaller messages. Gravel already looks like noise, which makes it hard.":
        "Ces photos ne viennent pas de BOSSbase : des erreurs sont normales, et nous les montrons. Le modèle a été entraîné sur des images pleines (100 %) : il rate souvent les petits messages. Le gravier ressemble déjà à du bruit, donc c’est un cas difficile.",
    # where is it
    "The app hides random data in **one square** of the photo. The methods below do not know where: they get only the changed photo.":
        "Le site cache des données aléatoires dans **un carré** de la photo. Les méthodes ne savent pas où : elles reçoivent seulement la photo modifiée.",
    "Size of the area": "Taille de la zone",
    "Hide and find": "Cacher et chercher",
    "What the methods see": "Ce que voient les méthodes",
    "The truth: changed pixels (red), about half of the area (blue)":
        "La vérité : pixels changés (rouge), environ la moitié de la zone (bleu)",
    "The truth: nothing is hidden": "La vérité : rien n’est caché",
    "Looking for the area…": "Recherche de la zone…",
    "FalsUNetLite, our network": "FalsUNetLite, notre réseau",
    "Sample Pairs Analysis, a formula from 2003": "Sample Pairs Analysis, une formule de 2003",
    "Sample Pairs Analysis, in a sliding window": "Sample Pairs Analysis, fenêtre glissante",
    "Chi-square, block by block": "Khi-deux, bloc par bloc",
    "Found **{hit:.0%}** of the area. Wrongly marked **{extra:.0%}** of the rest.":
        "**{hit:.0%}** de la zone trouvée. **{extra:.0%}** du reste marqué à tort.",
    "Nothing is hidden. Wrongly marked **{extra:.0%}** of the photo.":
        "Rien n’est caché. **{extra:.0%}** de la photo marquée à tort.",
    "This photo looks like noise almost everywhere, so Sample Pairs Analysis cannot be trusted on it.":
        "Cette photo ressemble à du bruit presque partout : la Sample Pairs Analysis n’est pas fiable ici.",
    "Red: where the method points. Blue: the true area. The network is adapted from the encoder-decoder idea of Fals-Unet (El Biach et al., 2021).":
        "Rouge : ce que la méthode désigne. Bleu : la vraie zone. Le réseau est adapté de l’encodeur-décodeur de Fals-Unet (El Biach et al., 2021).",
    "Red: where the method points. Blue: the true area. Both are formulas without training. The GRU gives one answer for the whole photo, so it has no map here.":
        "Rouge : ce que la méthode désigne. Bleu : la vraie zone. Ce sont deux formules sans entraînement. Le GRU donne une seule réponse pour toute la photo, donc il n’a pas de carte ici.",
    # edited photo
    "Was this photo edited, and where? The network learned from edits that we made ourselves on BOSSbase photos: pasted, copied and erased regions.":
        "Cette photo a-t-elle été retouchée, et où ? Le réseau a appris sur des retouches que nous avons faites nous-mêmes sur des photos de BOSSbase : zones collées, copiées et effacées.",
    "Edit": "Retouche",
    "Paste from another photo": "Coller depuis une autre photo",
    "Copy a part of the photo": "Copier une partie de la photo",
    "Erase a part": "Effacer une partie",
    "Edit and check": "Retoucher et vérifier",
    "Checking both versions…": "Vérification des deux versions…",
    "Checking the photo…": "Vérification de la photo…",
    "Edited": "Retouchée",
    "Network says": "Réponse du réseau",
    "edited": "retouchée",
    "no edit found": "aucune retouche trouvée",
    "traces of editing": "traces de retouche",
    "Correct": "Correct",
    "Wrong: edit missed": "Erreur : retouche ratée",
    "Where the network points (red)": "Ce que le réseau désigne (rouge)",
    "Where the network points (red), true edit (blue)": "Ce que le réseau désigne (rouge), vraie retouche (bleu)",
    "Wrongly marked **{extra:.0%}** of the photo.": "**{extra:.0%}** de la photo marquée à tort.",
    "Or check your own photo": "Ou vérifiez votre propre photo",
    "Only the central part, up to 1024×1024 pixels, is checked.":
        "Seule la partie centrale est vérifiée, jusqu’à 1024×1024 pixels.",
    "A study tool, not proof. It knows only simple edits, in grayscale. It can miss photos that were resized, sent by a messaging app or changed by AI, and it can accuse clean ones.":
        "Un outil d’étude, pas une preuve. Il connaît seulement des retouches simples, en niveaux de gris. Il peut rater une photo redimensionnée, envoyée par messagerie ou modifiée par une IA, et accuser une photo propre.",
    # hide and reveal
    "Message": "Message",
    "Cover image": "Image de départ",
    "Converted to grayscale.": "Convertie en niveaux de gris.",
    "This image is too small to hold a message.": "Cette image est trop petite pour contenir un message.",
    "Capacity: {n:,} bytes": "Capacité : {n:,} octets",
    "Hide message": "Cacher le message",
    "message too long for this image": "Ce message est trop long pour cette image.",
    "Before": "Avant",
    "After: the message is inside": "Après : le message est dedans",
    "Send the PNG as a file: messaging apps recompress images, which destroys the message.":
        "Envoyez le PNG comme un fichier : les messageries recompressent les images, ce qui détruit le message.",
    "Download stego PNG": "Télécharger l’image avec le message",
    "Stego PNG": "Image PNG avec un message",
    "Image was not grayscale; converted, which may destroy the message.":
        "L’image n’était pas en niveaux de gris. Elle a été convertie, ce qui peut détruire le message.",
    "No message hidden with this app was found.": "Aucun message caché avec ce site n’a été trouvé.",
    "Found {n} bytes.": "{n} octets trouvés.",
    "(empty message)": "(message vide)",
    "This image is too large. Use one under 25 megapixels.":
        "Cette image est trop grande. Choisissez-en une de moins de 25 mégapixels.",
    "This image has more than 8 bits per pixel. Save it as an 8-bit PNG.":
        "Cette image a plus de 8 bits par pixel. Enregistrez-la en PNG 8 bits.",
    "This file could not be read as an image.": "Ce fichier n’a pas pu être lu comme une image.",
    # analyze
    "Image to analyze": "Image à analyser",
    "The image": "L’image",
    "Last bits only": "Derniers bits seuls",
    "After the KV filter (×40)": "Après le filtre KV (×40)",
    "Median local variance (texture): {v:.1f}": "Variance locale médiane (texture) : {v:.1f}",
    "The {model} needs an image of at least 256×256 pixels.":
        "Le {model} a besoin d’une image d’au moins 256×256 pixels.",
    "The {model} looks at the central 256×256 pixels, as in training.":
        "Le {model} regarde les 256×256 pixels du centre, comme à l’entraînement.",
    "Asking the CNN…": "Le CNN réfléchit…",
    "{name}. **Preliminary**: {run}, trained on {trained_on}. Test AUC {auc:.3f} on BOSSbase at that payload.":
        "{name}. **Préliminaire** : {run}, entraîné sur {trained_on}. AUC de test {auc:.3f} sur BOSSbase pour cette quantité.",
    "CNN A2 (SRM filters + residual blocks)": "CNN A2 (filtres SRM + blocs résiduels)",
    "QUICK run (3 epochs at most), seed 0, 2,000 BOSSbase images":
        "essai court (3 époques au maximum), graine 0, 2 000 images de BOSSbase",
    "QUICK run, seed 0, 2,000 BOSSbase images": "essai court, graine 0, 2 000 images de BOSSbase",
    "100 % payload, random placement": "100 % des pixels utilisés, dans un ordre aléatoire",
    "The CNN learned from BOSSbase photos only. On other photos, and on photos that were once JPEG files, false alarms are common.":
        "Le CNN a appris seulement sur des photos de BOSSbase. Sur d’autres photos, et sur celles qui ont été en JPEG, les fausses alertes sont fréquentes.",
    "Sample Pairs Analysis: estimated share of pixels used": "Sample Pairs Analysis : part estimée des pixels utilisés",
    "Where data seems to be (red)": "Où il semble y avoir des données (rouge)",
    "Too textured for this test (gray)": "Trop texturé pour ce test (gris)",
    "Grad-CAM: where the score comes from (not a map of the message)":
        "Grad-CAM : d’où vient le score (ce n’est pas une carte du message)",
    "p (near 1 = suspicious)": "p (proche de 1 = suspect)",
    "Whole-image chi-square p": "Khi-deux p, image entière",
    "chi-square p": "khi-deux p",
    "fraction of pixels scanned ×20": "part des pixels parcourus ×20",
    "Chi-square expects random-looking bits. Plain text is not random, so typed messages can stay near 0 even in a full image.":
        "Le khi-deux attend des bits d’apparence aléatoire. Un texte ne l’est pas : un message tapé au clavier peut rester proche de 0, même dans une image pleine.",
    # report
    "The project in one page": "Le projet en une page",
    "We hide data in the last bit of the pixels, where nobody can see it, and ask: **what must a detector be shown before it can see the invisible?** Aya looks at the image itself with filters and CNNs. Kaoutar reads statistics, block by block, with RNNs.":
        "Nous cachons des données dans le dernier bit des pixels, là où personne ne les voit, et nous demandons : **que faut-il montrer à un détecteur pour qu’il voie l’invisible ?** Aya regarde l’image elle-même, avec des filtres et des CNN. Kaoutar lit des statistiques, bloc par bloc, avec des RNN.",
    "Clean photo": "Photo propre",
    "Its last bits only": "Ses derniers bits seuls",
    "After a filter: the noise that detectors read": "Après un filtre : le bruit que lisent les détecteurs",
    "A formula from 2003 still beats our networks": "Une formule de 2003 bat encore nos réseaux",
    "AUC: the chance that a photo with hidden data gets a higher score than a clean one.":
        "AUC : la probabilité qu’une photo avec données ait un score plus haut qu’une photo propre.",
    "Test AUC on 300 BOSSbase photos and their versions with hidden data, random placement. Networks: one seed, at most 3 epochs per stage (preliminary).":
        "AUC de test sur 300 photos de BOSSbase et leurs versions avec données, placées au hasard. Réseaux : une graine, 3 époques au maximum par étape (préliminaire).",
    "Sample Pairs Analysis knows exactly how the data was hidden, and needs no training. With another way of hiding it should fail, and a network could still learn. We have not tested that yet.":
        "La Sample Pairs Analysis connaît exactement la façon de cacher, et n’a pas besoin d’entraînement. Avec une autre façon de cacher, elle devrait échouer, alors qu’un réseau pourrait encore apprendre. Nous ne l’avons pas encore testé.",
    "Hiding in texture fools a detector, until it learns the trick":
        "Cacher dans la texture trompe un détecteur, jusqu’à ce qu’il apprenne la ruse",
    "10 % of the pixels used. The predictions for the residual detector were written before the run. The Sample Pairs run was added later, as a check.":
        "10 % des pixels utilisés. Les prédictions pour le détecteur sur résidus ont été écrites avant l’expérience. L’essai avec Sample Pairs a été ajouté après, comme vérification.",
    "Where is the data?": "Où sont les données ?",
    "Method": "Méthode",
    "Pixel F1 (1 = perfect)": "F1 par pixel (1 = parfait)",
    "Clean pixels wrongly marked": "Pixels propres marqués à tort",
    "Limits": "Limites",
    "- The networks had one short training run. The full runs, with 3 seeds, are still to come.\n- One way of hiding (LSB replacement), one set of 2,000 grayscale photos.\n- The networks for maps are adapted from Fals-Unet (El Biach et al., 2021).":
        "- Les réseaux ont eu un seul entraînement court. L’entraînement complet, avec 3 graines, reste à faire.\n- Une seule façon de cacher (remplacement du dernier bit), une seule base de 2 000 photos grises.\n- FalsUNetLite est adapté de Fals-Unet (El Biach et al., 2021).",
    "Code and details: [CNN track, Aya](https://github.com/Aya04LA/stego-cnn) · [RNN track, Kaoutar](https://github.com/K40ut4r/stego-rnn)":
        "Code et détails : [partie CNN, Aya](https://github.com/Aya04LA/stego-cnn) · [partie RNN, Kaoutar](https://github.com/K40ut4r/stego-rnn)",
    # names in results.json and chart labels
    "Sample Pairs Analysis (formula, 2003)": "Sample Pairs Analysis (formule, 2003)",
    "Residual statistics + logistic regression": "Résidus + régression logistique",
    "CNN A2 (7 filters)": "CNN A2 (7 filtres)",
    "CNN A1 (1 filter)": "CNN A1 (1 filtre)",
    "GRU on block features": "GRU sur les blocs",
    "LSTM on block features": "LSTM sur les blocs",
    "Chi-square (formula, 1999)": "Khi-deux (formule, 1999)",
    "CNN A0 (raw pixels)": "CNN A0 (pixels bruts)",
    "Sample Pairs Analysis, sliding window": "Sample Pairs Analysis, fenêtre glissante",
    "FalsUNetLite (network)": "FalsUNetLite (réseau)",
    "DilatedLocalizer (network)": "DilatedLocalizer (réseau)",
    "Residual statistics": "Résidus",
    "formula": "formule",
    "simple model": "modèle simple",
    "network": "réseau",
    "chance": "hasard",
    "perfect": "parfait",
    "hidden at random": "caché au hasard",
    "hidden in texture,\ndetector surprised": "dans la texture,\ndétecteur surpris",
    "hidden in texture,\ndetector knows it": "dans la texture,\ndétecteur informé",
    "test AUC": "AUC de test",
}
