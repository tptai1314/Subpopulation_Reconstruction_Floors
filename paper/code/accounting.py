"""Record-level accountant for independent Poisson inclusion and clipped Gaussian sums."""
import math

ORDERS = tuple(range(2, 33))


def step_rdp(order, rate, noise):
    if not 0 <= rate <= 1 or noise <= 0 or order < 2:
        raise ValueError("Expected an integer order >= 2, a probability, and positive noise")
    if rate == 0:
        return 0.0
    if rate == 1:
        return order / (2 * noise**2)
    terms = [
        math.log(math.comb(order, j)) + j * math.log(rate)
        + (order - j) * math.log1p(-rate) + j * (j - 1) / (2 * noise**2)
        for j in range(order + 1)
    ]
    peak = max(terms)
    return (peak + math.log(sum(math.exp(t - peak) for t in terms))) / (order - 1)


def epsilon(rate, noise, steps, delta):
    if not (0 < delta < 1) or steps < 1:
        raise ValueError("Invalid ledger")
    return min(steps * step_rdp(a, rate, noise) + math.log(1 / delta) / (a - 1)
               for a in ORDERS)


def calibrate(rate, eps, steps, delta):
    if eps <= math.log(1 / delta) / (max(ORDERS) - 1):
        raise ValueError("Increase the order grid for this epsilon")
    low, high = 0.01, 1.0
    while epsilon(rate, high, steps, delta) > eps:
        high *= 2
    for _ in range(44):
        mid = (low + high) / 2
        if epsilon(rate, mid, steps, delta) > eps:
            low = mid
        else:
            high = mid
    return high


def leakage(rate, noise, steps):
    # A forward KL upper bound in nats. Both alternatives hold separately.
    return steps * min(step_rdp(2, rate, noise), rate / (2 * noise**2))
