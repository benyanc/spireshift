# main-v23: campfire pairs whose Smith side finishes its upgrade

## Why

In main-v22's first 11 rounds, 14 of 71 Smith-or-Rest pairs had a Smith side that opened
the upgrade menu, cancelled, and then rested (cancelling returns to the campfire menu with
Rest and Smith still offered; in normal runs the model rested after 369 of 382 cancels).
Those pairs compared two rests, with the result credited to the answer Smith: about one
campfire pair in five was noise. In normal runs only 6.5% of Smith answers were cancelled:
the pairs' Smith side is made to answer Smith where the policy would often rest, and it
backed out.

## Change

Everything is declared in `PLANS["main-v23"]`: main-v22 with `smith_commit`. It continues
from main-v22's latest saved state (round 20) at its held rate, with new training worlds
(`SP1RESH1FTA8FA`) and the same 256 fixed test games.

At a campfire pair (Smith-or-Rest pairs and campfire branch pairs), a side whose first
answer is Smith finishes its upgrade: until it confirms one, its card menus draw from the
policy over the answers that do not cancel (`entity_policy.upgrade_answers`). The card is
still the policy's choice, in proportion to its probabilities; the recorded probability
is that of the restricted draw. This is the same kind of restriction pairs already use
(a grouped pair's sides draw from the policy over their own answer groups; a card-pick
pair's second side over the other cards). Only the branch menu's own Smith commits: later
campfires in the same game, the resting side and all other games are the plain policy.
Learning is unchanged: a branch game is credited on its first answer only.

Every Smith-or-Rest pair now compares resting with a real upgrade of the policy's card,
and `branches.by_menu.rest_or_smith.smith_cards` (main-v22) fills with real cards; a
"cancel" there would be a defect, and the control check refuses it.

## Running

`scripts/start-entity-v23.sh` runs the short check `control-v23` (main-v22's latest
state, two tiny rounds with 4 campfire pairs each), then starts main-v23 detached only if
the check passes. With `AFTER_V22_ROUND=20` it first waits for main-v22 to stop cleanly
after round 20 (its `tuning.json` `"stop_after_round": 20`) and starts nothing after any
other stop; if the check then fails, it resumes main-v22 instead.
