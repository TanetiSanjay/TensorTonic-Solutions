def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:

    for step in range(steps):
        grad = 2 * a * x0 + b
        x0   = x0 - lr * grad
    
    # Write code here
    return x0