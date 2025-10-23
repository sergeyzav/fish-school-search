# Fish School Search

This project is a Python implementation of the Fish School Search (FSS) optimization algorithm. FSS is a swarm intelligence algorithm inspired by the collective behavior of fish schools. It is used to find the optimal solution for complex problems.

For a detailed explanation of the algorithm, please refer to the [Fish School Search Wikipedia page](https://en.wikipedia.org/wiki/Fish_School_Search).

## How it works

The algorithm simulates a school of fish swimming in a search space, where each fish represents a possible solution to the optimization problem. The fish move according to a set of simple rules that govern their individual and collective behavior. The goal of the fish is to find the location with the most food, which corresponds to the optimal solution of the problem.

## Project Structure

- `fss/fss.py`: Contains the main implementation of the Fish School Search algorithm.
- `test-fss.py`: Includes several test cases for the FSS algorithm, using different mathematical functions to evaluate its performance.
- `visualization.py`: Provides tools to visualize the optimization process in 3D, showing how the fish school moves towards the optimal solution.
- `convergence.py`: A utility to plot the convergence of the algorithm over iterations, helping to analyze its efficiency.

## How to use

1. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the tests:**
   ```bash
   python test-fss.py
   ```
This will execute the test cases and display the results, including visualizations of the optimization process and convergence plots.

## Example Outputs

Here are examples from the five main test cases, showcasing the algorithm's performance on different optimization problems.

### Test 1: Paraboloid Function

This test optimizes a simple paraboloid function to find its maximum point.

**Function:**
```python
lambda x: -0.1 * (x[0] * x[0] + x[1] * x[1]) + 20
```

**Output:**
```
theoretical maximum:  [0 0]
value at maximum point:  20
maximum found by FSS:  [0.00390648 0.00221113]
value at FSS maximum:  19.999997985030472
|x' - x|:  0.003906482567414353
|f(x') - f(x)| : 2.0149695281190816e-06
time:  0.1240992546081543 sec
```

**Visualization:**

<p align="center">
  <img src="images/test1.png" alt="Algorithm Visualization for Test 1">
</p>
<p align="center">
  <img src="images/test1.gif" alt="Algorithm Animation for Test 1">
</p>

---

### Test 2: Sine Function

This test involves a trigonometric function with multiple local maxima.

**Function:**
```python
lambda x: 10 * (np.sin(0.1*x[0]) + np.sin(0.1*x[1])) + 20
```

**Output:**
```
theoretical maximum:  [15.70796327 15.70796327]
value at maximum point:  40
maximum found by FSS:  [15.7066616  15.70468769]
value at FSS maximum:  39.999999378814195
|x' - x|:  0.003275573956743827
|f(x') - f(x)| : 6.211858050164665e-07
time:  0.1242971420288086 sec
```

**Visualization:**

<p align="center">
  <img src="images/test2.png" alt="Algorithm Visualization for Test 2">
</p>
<p align="center">
  <img src="images/test2.gif" alt="Algorithm Animation for Test 2">
</p>

---

### Test 3: Rosenbrock Function

This test uses the Rosenbrock function, a classic optimization problem known for its narrow, parabolic-shaped valley.

**Function:**
```python
def rosenbrock_func(x, y):
    return (1 - x)*(1 - x) + 100*(y - x*x)*(y - x*x)

# The optimizer uses:
lambda x: 200 - rosenbrock_func(x[0], x[1])
```

**Output:**
```
theoretical maximum:  [0 0]
value at maximum point:  200
maximum found by FSS:  [0.53984317 0.28705541]
value at FSS maximum:  199.78634142459111
|x' - x|:  0.5398431716237746
|f(x') - f(x)| : 0.21365857540888555
time:  0.11975598335266113 sec
```

**Visualization:**

<p align="center">
  <img src="images/test3.png" alt="Algorithm Visualization for Test 3">
</p>
<p align="center">
  <img src="images/test3.gif" alt="Algorithm Animation for Test 3">
</p>

---

### Test 4: Ackley Function

This test features the Ackley function, which has a large number of local optima, making it challenging for optimization algorithms.

**Function:**
```python
def ackley_func(x, y):
    return -20 * np.exp(-0.2*np.sqrt(0.5*(x*x + y*y))) 
           - np.exp(0.5*(np.cos(2*np.pi*x) + np.cos(2*np.pi*y))) + np.exp(1) + 20

# The optimizer uses:
lambda x: 20 - ackley_func(x[0], x[1])
```

**Output:**
```
theoretical maximum:  [0 0]
value at maximum point:  20
maximum found by FSS:  [0.00249461 0.00465422]
value at FSS maximum:  19.984321787547856
|x' - x|:  0.00465422455972405
|f(x') - f(x)| : 0.01567821245214418
time:  0.16313791275024414 sec
```

**Visualization:**

<p align="center">
  <img src="images/test4.png" alt="Algorithm Visualization for Test 4">
</p>
<p align="center">
  <img src="images/test4.gif" alt="Algorithm Animation for Test 4">
</p>

---

### Test 5: Holder Table Function

This test uses the Holder Table function, known for having multiple global minima, making it a difficult test for global optimization.

**Function:**
```python
def holder_func(x, y):
    return np.abs(np.sin(x)*np.cos(y)*np.exp(np.abs(1 - np.sqrt(x*x + y*y)/np.pi)))

# The optimizer uses:
lambda x: holder_func(x[0], x[1])
```

**Output:**
```
theoretical maximum:  [ 8.05502 -9.66459]
value at maximum point:  19.2085
maximum found by FSS:  [-8.05838631 -9.66594756]
value at FSS maximum:  19.208371345672216
|x' - x|:  16.11340631240672
|f(x') - f(x)| : 0.00012865432778497166
```

**Visualization:**

<p align="center">
  <img src="images/test5.png" alt="Algorithm Visualization for Test 5">
</p>
<p align="center">
  <img src="images/test5.gif" alt="Algorithm Animation for Test 5">
</p>

---

### Test 6: Multi-dimensional Rosenbrock Function

This test extends the Rosenbrock function to four dimensions, increasing the complexity of the optimization task.

**Function:**
```python
def rosenbrock_func(x):
    return sum((1 - x[i])*(1 - x[i]) + 100*(x[i+1] - x[i]*x[i])*(x[i+1] - x[i]*x[i]) for i in range(1, len(x) - 1, 1))

# The optimizer uses:
lambda x: 200 - rosenbrock_func(x)
```

**Output:**
```
theoretical maximum:  [1 1 1 1]
value at maximum point:  200
maximum found by FSS:  [1.55898523 0.85337821 0.72859027 0.53137733]
value at FSS maximum:  199.9047990582567
|x' - x|:  0.558985231781995
|f(x') - f(x)| : 0.0952009417432862
time:  0.687190055847168 sec
```

**Visualization:**

*(Note: 4D function visualization is not available, this is a 2D representation of convergence)*
<p align="center">
  <img src="images/test6.png" alt="Algorithm Visualization for Test 6">
</p>
