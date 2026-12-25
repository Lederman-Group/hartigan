# Algorithm guide

Hartigan's method moves single points between clusters whenever this lowers
the sum of squared errors (SSE). Moving point *x* (weight *w*) from cluster
*a* to *b* changes the SSE by exactly

$$\Delta = w\frac{W_b}{W_b + w}\lVert x - c_b\rVert^2 - w\frac{W_a}{W_a - w}\lVert x - c_a\rVert^2 .$$

Its fixed points ("Hartigan-stable" partitions) form a subset of Lloyd's fixed
points (Telgarsky & Vattani 2010); from the same start Hartigan often ends at
a lower SSE than Lloyd, but not always.  See the table in the
[README](index.md) for the available algorithms,
[DESIGN](design.md#2-algorithms) for the exact specification of each and
[References and deviations](conventions.md) for how each differs from its
reference.

Rules of thumb for choosing an algorithm: "Which algorithm when" on the
[home page](index.md#which-algorithm-when).

Stopping rules (`fit_info_["stop_reason"]`): see the
[table](conventions.md#stop-rules).
