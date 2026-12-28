"""French texts that only Aya's site uses. The shared ones are in i18n.py."""
from i18n import FR

FR.update({
    "A photo can carry a message that nobody can see. This site hides one, then asks detectors to find it: the networks that Aya built, and a formula from 2003 that Kaoutar programmed. **So far, the formula wins.**":
        "Une photo peut transporter un message que personne ne voit. Ce site en cache un, puis demande à des détecteurs de le trouver : les réseaux construits par Aya, et une formule de 2003 programmée par Kaoutar. **Pour l’instant, la formule gagne.**",
    "This image is too large. Use one of 12 megapixels at most.":
        "Cette image est trop grande. Choisissez-en une de 12 mégapixels au maximum.",
    "Everything below looks at the central 256×256 pixels, the size used in training.":
        "Tout ce qui suit regarde les 256×256 pixels du centre, la taille utilisée à l’entraînement.",
    "clean": "propre",
    "hidden data": "données cachées",
    "At the threshold or above, the answer is “hidden data”. The score is not a probability.":
        "À partir du seuil, la réponse est « données cachées ». Le score n’est pas une probabilité.",
    "On the photographer, the detector raises a false alarm on the original too.":
        "Sur le photographe, le détecteur se trompe aussi sur l’originale : c’est une fausse alerte.",
    "The message is **not** encrypted: anyone with this site can read it.":
        "Le message n’est **pas** chiffré : toute personne qui utilise ce site peut le lire.",
    "Write a message first.": "Écrivez d’abord un message.",
    "This message uses **{v:.2%}** of the pixels.": "Ce message utilise **{v:.2%}** des pixels.",
    "Our detectors were tested on photos where at least 10 % of the pixels are used. Expect them to miss a message this small.":
        "Nos détecteurs ont été testés sur des photos où au moins 10 % des pixels sont utilisés. Ils rateront sans doute un message aussi petit.",
    "PNG files keep hidden data. JPEG compression destroys it.":
        "Un fichier PNG garde les données cachées. La compression JPEG les détruit.",
    "This is a JPEG, so data hidden our way cannot have survived in it. If a detector answers “hidden data” below, it is a false alarm.":
        "C’est un JPEG : des données cachées à notre façon n’ont pas pu y survivre. Si un détecteur répond « données cachées » ci-dessous, c’est une fausse alerte.",
    "The more texture, the harder it is to see hidden data. The KV filter removes the picture and keeps the noise. The CNN starts with filters of this kind.":
        "Plus il y a de texture, plus les données cachées sont difficiles à voir. Le filtre KV enlève l’image et garde le bruit. Le CNN commence par des filtres de ce type.",
    "On a clean photo this is often a few percent, not exactly 0.":
        "Sur une photo propre, c’est souvent quelques pour cent, pas exactement 0.",
    "**The two methods disagree.** Sample Pairs Analysis made fewer mistakes in our tests, so this is probably a false alarm of the CNN, or a very small message.":
        "**Les deux méthodes ne sont pas d’accord.** La Sample Pairs Analysis s’est moins trompée dans nos tests : c’est sans doute une fausse alerte du CNN, ou un très petit message.",
    "**The two methods disagree.** Sample Pairs Analysis made fewer mistakes in our tests, so this photo may well carry hidden data that the CNN missed.":
        "**Les deux méthodes ne sont pas d’accord.** La Sample Pairs Analysis s’est moins trompée dans nos tests : cette photo contient peut-être des données que le CNN a ratées.",
    "**The two methods agree:** this photo probably carries hidden data.":
        "**Les deux méthodes sont d’accord :** cette photo contient sans doute des données cachées.",
    "Neither method sees anything. **This does not prove that nothing is hidden:** small messages escape both.":
        "Aucune des deux méthodes ne voit quelque chose. **Cela ne prouve pas que rien n’est caché :** les petits messages échappent aux deux.",
    "Experimental detectors, tested only on data hidden by replacing the last bit (LSB) of grayscale 256×256 photos from BOSSbase.":
        "Détecteurs expérimentaux, testés seulement sur des données cachées dans le dernier bit (LSB) de photos grises 256×256 de BOSSbase.",
})
