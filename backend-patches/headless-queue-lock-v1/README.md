# The host's queue of waiting game steps is safe for two threads

Applied after `headless-lords-parasol-v1`, over host v61, to make game build v67 for the
entity player (main-v30). One source file changes, `src/Sts2Headless/RunSimulator.cs`, and
in it only the class `InlineSynchronizationContext`.

**The defect.** The host keeps the game steps that wait their turn in a plain queue. The
thread that handles the player's answers drains it, and so does any other thread on which a
game task finishes. Both looked whether something was waiting and then took it, without a
lock. When both saw the same last step, the second one found nothing and stopped with
"Queue empty". On the command thread that refused the player's answer; on another thread
nothing catches it, which ends the whole game program.

**The change.** Every step on the queue and on its "a step is running" flag is taken under
one lock. Looking and taking are one operation, and a step added just as a drain ends is
no longer left behind. The steps themselves run outside the lock, because some of them wait
for the player's next answer.

On one thread the order of the steps is unchanged. Two threads can still run different
steps at the same time, as before: this patch protects the queue, not the game's own state.
