"""Writes data/prompts_long.txt: 128 prompts of a few hundred tokens each, one
per line, for the workloads that need a real prefill (configs/qwen_moe_heavy.yaml).

    python scripts/make_prompts.py

Each prompt is an instruction, a paragraph of background notes on the topic and
a fixed list of requirements. Ordered style-major (8 styles x 16 topics), so a
batch of 64 covers every topic four times.
"""
from __future__ import annotations

import os

STYLES = [
    "Write a detailed explanation of {}.",
    "Summarise the key ideas behind {} for a new student.",
    "Give a step-by-step account of {}.",
    "Discuss common misconceptions about {}.",
    "Explain why {} matters today, with concrete examples.",
    "Write a short lecture introducing {} to a general audience.",
    "Compare two different ways of thinking about {}.",
    "List the most important open questions about {} and explain each one.",
]

REQUIREMENTS = (
    "Begin with a one-sentence overview. Organise the answer into clearly separated paragraphs, each with a "
    "single main point. Define every technical term the first time it appears. Give at least two concrete "
    "examples and say why each one is relevant. Point out one place where the background notes are incomplete "
    "or oversimplified. Finish with a brief summary of what a reader should remember. Write in plain, precise "
    "English and do not use bullet points."
)

TOPICS = [
    ("the history of the printing press",
     "Johannes Gutenberg developed a press with movable metal type in Mainz around 1450, combining a hand mould "
     "for casting letters, an oil-based ink and a screw press adapted from wine and paper making. The Gutenberg "
     "Bible was completed in about 1455. Earlier, woodblock printing was widespread in China, and movable type "
     "was made from ceramic by Bi Sheng in the eleventh century and from metal in Korea, where the Jikji was "
     "printed in 1377. In Europe the press spread to more than two hundred towns by 1500. Cheaper books raised "
     "literacy, standardised spelling and languages, and helped the Reformation and the Scientific Revolution "
     "by letting ideas and data circulate quickly and in identical copies."),
    ("how vaccines train the immune system",
     "A vaccine exposes the body to a harmless form or fragment of a pathogen, called an antigen, so that the "
     "adaptive immune system can prepare without the risk of the disease. Dendritic cells take up the antigen "
     "and present it to T cells in the lymph nodes. Helper T cells then stimulate B cells, which multiply and "
     "mature into plasma cells that secrete antibodies. Some B and T cells become long-lived memory cells that "
     "respond faster and more strongly on later exposure. Vaccines may contain weakened or inactivated "
     "organisms, purified proteins, or messenger RNA that instructs cells to make the antigen. Adjuvants "
     "strengthen the response, and booster doses refresh memory. High coverage also protects unvaccinated "
     "people through herd immunity."),
    ("the causes of the 2008 financial crisis",
     "In the early 2000s low interest rates and rising house prices in the United States encouraged lenders to "
     "issue mortgages to borrowers with weak credit, often with low initial rates that later reset. Banks "
     "pooled these subprime loans into mortgage-backed securities and collateralised debt obligations, many of "
     "which received top ratings from credit agencies. Financial institutions held these assets with high "
     "leverage and funded them with short-term borrowing. When house prices fell from 2006, defaults rose and "
     "the securities lost value. Bear Stearns was rescued in March 2008, Lehman Brothers went bankrupt in "
     "September 2008, and the insurer AIG was bailed out because of its credit default swaps. Credit markets "
     "froze, and a deep global recession followed."),
    ("how a compiler turns source code into machine code",
     "A compiler translates a program in several stages. The lexer splits the source text into tokens such as "
     "identifiers, numbers and operators. The parser checks the tokens against the grammar of the language and "
     "builds an abstract syntax tree. Semantic analysis resolves names, checks types and reports errors. The "
     "tree is then lowered to an intermediate representation, often in static single assignment form, on which "
     "optimisations such as constant folding, inlining, dead code elimination and loop transformations are "
     "applied. The back end selects machine instructions for the target processor, assigns values to registers "
     "and emits assembly or object code. Finally a linker combines object files and libraries into an "
     "executable, resolving references between them."),
    ("the life cycle of a star",
     "Stars form when a dense region of a molecular cloud collapses under gravity. The contracting protostar "
     "heats up until hydrogen fusion begins in its core, and it then spends most of its life on the main "
     "sequence, where the outward pressure from fusion balances gravity. Mass decides what follows. A star "
     "like the Sun lasts about ten billion years, swells into a red giant, fuses helium into carbon and oxygen, "
     "sheds its outer layers as a planetary nebula and leaves a white dwarf. Stars above roughly eight solar "
     "masses burn through heavier elements up to iron in a few million years, then explode as core-collapse "
     "supernovae, leaving a neutron star or a black hole and enriching space with heavy elements."),
    ("why the Roman Empire declined",
     "Historians offer many causes for the fall of the western Roman Empire, traditionally dated to 476, when "
     "Odoacer deposed the emperor Romulus Augustulus. During the crisis of the third century the empire "
     "suffered civil wars, rapid turnover of emperors, plague and a debased currency. Diocletian divided the "
     "administration, and after 395 the eastern and western halves were ruled separately. The west faced heavy "
     "taxation, a shrinking economy, reliance on barbarian soldiers and commanders, and pressure on its "
     "frontiers as Goths, Vandals and others moved in, partly driven by the Huns. Rome was sacked in 410 and "
     "455, and the loss of North Africa removed vital grain and revenue. The eastern empire survived until "
     "1453."),
    ("how public-key cryptography works",
     "Public-key cryptography uses a pair of mathematically related keys. The public key can be shared with "
     "anyone, while the private key is kept secret. A message encrypted with the public key can only be "
     "decrypted with the private key, and a signature made with the private key can be checked by anyone with "
     "the public key. Security rests on problems that are easy in one direction and hard to reverse, such as "
     "factoring the product of two large primes in RSA or computing discrete logarithms on elliptic curves. "
     "Diffie and Hellman published the idea in 1976, and RSA followed in 1977. Because these operations are "
     "slow, protocols such as TLS use them to agree on a symmetric key, and certificates link public keys to "
     "identities."),
    ("the water cycle and its role in weather",
     "The water cycle moves water between the oceans, the atmosphere and the land. Energy from the Sun "
     "evaporates water from the sea surface and from soil, and plants release more through transpiration. As "
     "moist air rises it cools, and the vapour condenses on tiny particles to form clouds. Droplets or ice "
     "crystals grow until they fall as rain, snow or hail. Precipitation runs off into rivers, soaks into the "
     "ground to recharge aquifers, or is stored as snow and ice. Evaporation absorbs heat and condensation "
     "releases it, and this latent heat powers thunderstorms and tropical cyclones. Warmer air can hold about "
     "seven per cent more water vapour per degree Celsius, which intensifies heavy rainfall."),
    ("the rules and strategy of chess openings",
     "The opening is the first phase of a chess game, in which both players bring their pieces into play. The "
     "classical principles are to control the centre with pawns and pieces, develop the knights and bishops "
     "quickly, castle early to protect the king, and avoid moving the same piece twice or bringing the queen "
     "out too soon. Openings are grouped by their first moves. After the king's pawn advances two squares, "
     "common replies lead to the Ruy Lopez, the Italian Game, the Sicilian Defence and the French Defence. "
     "After the queen's pawn advances, the Queen's Gambit and the Indian defences are typical. A gambit gives "
     "up material, usually a pawn, for faster development. Opening theory is studied deeply with computer "
     "engines."),
    ("how transformers process language",
     "A transformer first splits text into tokens and maps each one to a vector called an embedding, with "
     "positional information added so that word order is known. The model then applies a stack of layers. In "
     "each layer, self-attention lets every token compute a weighted combination of the other tokens, using "
     "query, key and value projections spread over several attention heads. A feed-forward network then "
     "transforms each position separately, and residual connections with layer normalisation keep training "
     "stable. Language models of this kind are trained to predict the next token, and a causal mask prevents a "
     "position from seeing later ones. The architecture was introduced in 2017 in the paper Attention Is All "
     "You Need, and it replaced recurrence, which allowed far more parallel training."),
    ("the economics of renewable energy",
     "The cost of electricity from solar panels and wind turbines has fallen steeply since 2010 as "
     "manufacturing scaled up and designs improved, and in many regions new solar or onshore wind is now "
     "cheaper than new coal or gas plants. Analysts compare sources using the levelised cost of electricity, "
     "which spreads building and running costs over lifetime output. Renewables have high upfront capital "
     "costs and almost no fuel cost, so the interest rate on financing matters greatly. Their output varies "
     "with the weather, which creates extra system costs for storage, backup capacity and transmission lines. "
     "Governments have supported deployment with feed-in tariffs, auctions, tax credits and carbon prices. "
     "Falling battery prices are changing how grids balance supply and demand."),
    ("plate tectonics and earthquakes",
     "The outer shell of the Earth, the lithosphere, is broken into rigid plates that move a few centimetres a "
     "year over the weaker asthenosphere beneath. At divergent boundaries such as mid-ocean ridges, plates "
     "separate and new crust forms. At convergent boundaries one plate sinks under another in a subduction "
     "zone, or continents collide and raise mountain ranges. At transform boundaries such as the San Andreas "
     "Fault, plates slide past each other. Friction locks the faults while stress builds up, and an earthquake "
     "occurs when the fault slips suddenly and releases the stored elastic energy as seismic waves. The largest "
     "earthquakes happen at subduction zones and can cause tsunamis. Size is reported on the moment magnitude "
     "scale, and most activity circles the Pacific."),
    ("the plot and themes of Hamlet",
     "Hamlet is a tragedy by William Shakespeare, written around 1600 and set at Elsinore in Denmark. The ghost "
     "of the dead king tells his son, Prince Hamlet, that he was murdered by his brother Claudius, who has "
     "taken the throne and married the queen, Gertrude. Hamlet pretends to be mad, stages a play to test the "
     "guilt of Claudius, and kills the counsellor Polonius by mistake. Ophelia, the daughter of Polonius, loses "
     "her mind and drowns, and her brother Laertes seeks revenge. In a final duel with a poisoned sword and a "
     "poisoned cup, Gertrude, Laertes, Claudius and Hamlet all die, and Fortinbras of Norway takes the crown. "
     "The play explores revenge, delay, madness, mortality and the gap between appearance and reality."),
    ("how databases keep transactions consistent",
     "A database transaction groups several operations so that they succeed or fail as one unit. The guarantees "
     "are summarised as ACID: atomicity, consistency, isolation and durability. To provide atomicity and "
     "durability, most systems use write-ahead logging, in which every change is recorded in a log on disk "
     "before the data pages are modified, so that after a crash the system can redo committed work and undo "
     "incomplete work. Isolation is enforced by concurrency control, either with locks, as in two-phase "
     "locking, or with multiversion concurrency control, where readers see a consistent snapshot. Weaker "
     "isolation levels trade some anomalies for speed. Constraints such as foreign keys are checked by the "
     "database, and distributed systems coordinate commits with protocols such as two-phase commit."),
    ("the physiology of long-distance running",
     "Long-distance running relies mainly on aerobic metabolism, in which muscles use oxygen to turn "
     "carbohydrate and fat into energy. Performance depends on three main factors: maximal oxygen uptake, the "
     "pace that can be held before lactate accumulates rapidly, and running economy, which is the oxygen cost "
     "of a given speed. Endurance training enlarges the stroke volume of the heart, increases blood volume, "
     "and adds capillaries and mitochondria in slow-twitch muscle fibres. The body stores enough glycogen for "
     "roughly ninety minutes to two hours of hard effort, and running out is known as hitting the wall. Heat "
     "is lost through sweating, so dehydration and hot weather raise heart rate and slow the runner. Tendons "
     "store and return elastic energy with each stride."),
    ("how GPS determines a position",
     "The Global Positioning System uses a constellation of at least twenty-four satellites orbiting about "
     "twenty thousand kilometres above the Earth. Each satellite carries atomic clocks and continuously "
     "broadcasts its position and the exact time of transmission. A receiver measures how long each signal "
     "took to arrive and multiplies by the speed of light to obtain a distance. Distances to three satellites "
     "would fix a position, but the clock in the receiver is inexpensive and inaccurate, so a fourth satellite "
     "is needed to solve for the time error as well. Accuracy is affected by delays in the ionosphere and "
     "troposphere, by reflected signals and by satellite geometry. The satellite clocks are also corrected for "
     "the effects of special and general relativity."),
]


def build() -> list[str]:
    return [
        f"{style.format(topic)} Use the background notes below as a starting point, but go beyond them. "
        f"Background notes: {notes} Requirements: {REQUIREMENTS}"
        for style in STYLES
        for topic, notes in TOPICS
    ]


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "data", "prompts_long.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prompts = build()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(prompts) + "\n")
    words = [len(p.split()) for p in prompts]
    print(f"wrote {len(prompts)} prompts to {path} ({min(words)}-{max(words)} words each)")
