# Mechanism-study validator audit

The first LassoNet training finished all24,000 updates and its worker audit.
The controller stopped before accepting it. Training used one CPU thread;
controller initialization replay used six. The largest difference was
1.1920928955078125e-7 across17 of32 logits. One-thread replay is bit-for-bit
identical. The repaired validator installs the same declared runtime profile
and passes the full saved-job verification without widening any tolerance.

No training was started or repeated by this audit. The original stopped study,
including its unaccepted state, remains unchanged. One completed training is
eligible for preservation in a separate continuation; the other13 initial
fits and all conditional stages remain unstarted. Its saved primary Recall@2
is100%, without ties; this single result is not a component comparison.

The continuation retains the original November25 06:08:42 Asia/Shanghai hard
deadline. Repair/preparation consumes the same12-hour envelope.
