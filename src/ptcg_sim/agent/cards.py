"""Card IDs for the chosen deck (docs/issues/04-deck-selection.md: Mega Lucario ex,
data/decks/lucario.csv). Card identity is game data, not authored expression --
these constants are independent of any particular notebook's naming.
"""

MAKUHITA = 673
HARIYAMA = 674
LUNATONE = 675
SOLROCK = 676
RIOLU = 677
MEGA_LUCARIO_EX = 678

DUSK_BALL = 1102
SWITCH = 1123
PREMIUM_POWER_PRO = 1141
FIGHTING_GONG = 1142
POKE_PAD = 1152
HERO_CAPE = 1159
BOSS_ORDERS = 1182
CARMINE = 1192
LILLIE_DETERMINATION = 1227
GRAVITY_MOUNTAIN = 1252
BASIC_FIGHTING_ENERGY = 6

MEGA_BRAVE_ATTACK_ID = 983  # Mega Lucario ex's high-cost, high-damage attack

# The line that actually attacks with Fighting-type damage; used to decide
# which Pokemon is worth pouring energy into.
ATTACKER_LINE = {RIOLU, MEGA_LUCARIO_EX, MAKUHITA, HARIYAMA}
PRIMARY_ATTACKER = MEGA_LUCARIO_EX
PRIMARY_ATTACKER_PRE_EVO = RIOLU
