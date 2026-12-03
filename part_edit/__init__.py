"""Collateral-priced editing of one model part (ShapeLab E25b, ported to chat models).

Pick a token-local part (a projection of a layer outside any loop). Build its target as a Gauss-Newton step through
the frozen suffix, h* = h - alpha (G + gamma I)^-1 g, where g is the gradient of each row's mean task loss at the
part's output and G the consumer Fisher at that output on general text. alpha is set so the predicted collateral,
1/2 alpha^2 mean g^T (G + gamma I)^-1 g, equals a chosen dial c (nats/token). Fit the part alone on cached inputs to
h* with the loss 1/2 (out - h*)^T (G + gamma I) (out - h*), refresh the target R times, and reinsert it.
"""
