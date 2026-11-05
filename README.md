# Project 1 : Online Learning - Perceptron vs Winnow

***Natalia Krikelli***

---

# Introduction

---

**This project specializes in online learning, a method of machine learning.**

<aside>
<img src="https://app.notion.com/icons/book_green.svg" alt="https://app.notion.com/icons/book_green.svg" width="40px" />

<u>**Online Learning</u> :**  A method in which new data arrives in a sequential order, each step  helps the algorithm to make better prediction. Instead of training with the entire dataset from the start.

</aside>

**Goal :** The main purpose of the project is to test Perceptron’s and Winnow’s efficiency on a sparse dataset. Calculate the number of cumulative mistakes depending on dimensions **”d”** of the dataset. 

# Implementation

---

## 1. Sparse Synthetic Dataset

---

The sparse synthetic dataset is a random generated dataset where the majority of the elements are irrelevant to the actual labeling rule.

In this project we will test the algorithms in the dimensions of d=[10 , 100 , 1000, 5000] where only 5 of those determine the label. Both Perceptron and Winnow are primarily designed for binary feature representations. Therefore the dataset will be a binary classification of 0s and 1s.

<aside>
<img src="https://app.notion.com/icons/tag_pink.svg" alt="https://app.notion.com/icons/tag_pink.svg" width="40px" />

<u>**Label Rule**</u> : Since the dataset is filled with 0s and 1s, by checking the first k features :

→ $y=1 \text{ , if } (x_1+x_2+x_3+\dots +x_k ) \ge 1$

→  else $y=0$

</aside>

This rule leaves the rest of the features unusable, they are noise to confuse the algorithms.

<u>**Example Dataset with 10 features (k=5) + Y as label :**</u>

| X0 | 0 | 0 |
| --- | --- | --- |
| X1 | 1 | 0 |
| X2 | 0 | 0 |
| X3 | 0 | 0 |
| X4 | 1 | 0 |
| X5 | 0 | 0 |
| X6 | 0 | 0 |
| X7 | 1 | 1 |
| X8 | 0 | 0 |
| X9 | 0 | 1 |
| Y | 1 | 0 |

**The winnow predicts 1 if**    $\sum x_{i} \cdot w_{i} \gt \Theta$    , where $\Theta$ is the threshold

---

> The OR rule helps the winnow develop the relevant weights when it encounters a mistake.  Let the threshold θ equal to d, the weights equal to ones and the k-relevant features have at least one feature equal to 1 *(take for example the first line of the dataset above).* The prediction will be false since  $\sum = 3 \lt \Theta$ , in this case the relevant weight will be promoted.
> 

## 2. Perceptron Algorithm

---

<aside>
<img src="https://app.notion.com/icons/circle-alternate_blue.svg" alt="https://app.notion.com/icons/circle-alternate_blue.svg" width="40px" />

**The perceptron algorithm is a binary classifier, using additive weight updates.** 

```c
1.  Initializing weights to 0

2.  Calculating Ŷ = Σ (x · w)

3.  If Ŷ ≠ Y update the weights 
    W_new = w + ( Y - Ŷ ) · x
```

| x   → | feature input |
| --- | --- |
| y  → | actual output |
| $\hat{y}$  → | predicted output |
| w →  | weights |
</aside>

### Code analysis

In order to represent online learning the `epoch`  variable is set one, this way the algorithm won’t run through the same data twice.  In other words the outside loop can be removed, but it is included for a complete image of the implementation.

The cumulative mistakes or  `mistake_bound`  is an array `size of n_samples`  that calculates the number or mistakes the perceptron produced from the first sample until the current sample. This array helps in order to compare the algorithm to different d values and with <u>**Winnow algorithm**</u>. 

The `score = np.dot(weights, x_t)`  computes the scalar product of the 2 vectors.

$$
x\cdot w = \sum_{i}^{d} x_i w_i 
$$

- If the `score > 0`  , the perceptron predicts **1**
- If the `score <= 0`  , the perceptron predicts **0**

The threshold is at 0, with an output of 0 or 1.

## 3. Winnow Algorithm

---

<aside>
<img src="https://app.notion.com/icons/circle-alternate_green.svg" alt="https://app.notion.com/icons/circle-alternate_green.svg" width="40px" />

**The winnow algorithm is a binary classifier, using multiplicative weight updates.**

```c
1.  Initializing weights to 1 instead of 0 
		due to multiplication and division by 2

2.  Calculating Ŷ = Σ (x · w)

3.  If Ŷ ≠ Y update the weights by promoting/demoting
    Specifically changing the weights on the active features - (labeled as 1)
    
    - Y=1 ≠ Ŷ=0 , false negative => active features get promoted
    - Y=0 ≠ Ŷ=1 , false positive => active features get demoted
```

</aside>

### Code analysis

The threshold is set to d as the default price, to help the algorithm succeed in sparse data including all the dimensions. By lowering the threshold it makes the algorithm **more likely to false positive on noise.**

The cumulative mistakes  or  `mistake_bound`  are calculated the same way as in the perceptron code.

After calculating the score, the algorithm checks the predictions. If there is a false prediction then there are 2 different formulas for updating the weights according to the active features. The active features are the $x_t = 1$ , that added the weight to the final score.

- **False <u>negative**</u> ⇒  predicted 0 when the answer was <u>**1**</u>
*The weights on the active features are multiplied by 2*
- **False <u>positive</u>**  ⇒   predicted 1 when the answer was <u>**0**</u>
*The weights on the active features are divided by 2*

The multiplicative weights appear to be having exponential growth or decrease to determine the noise in the dataset.

# Results

---

The winnow algorithm as expected produces less cumulative mistakes next to the perceptron. Both algorithms were tested with these factors.

| Samples | k-Relative Features | Dimensions  |
| --- | --- | --- |
| 2000 | 5 | 10,100,1000,5000 |

Tuning the **samples** and the **k-Relative features** to a fixed amount of 2000 and 5 , while the **dimensions** grow  through the numbers   $[ 10 , 100 , 1000 , 5000]$

### Single run

<aside>
<img src="https://app.notion.com/icons/seed_lightgray.svg" alt="https://app.notion.com/icons/seed_lightgray.svg" width="40px" />

*The table below describes the number of cumulative mistakes for each algorithm on different dimensions using <u>**seed = 42**</u>.*

</aside>

|  **d** | Perceptron | Winnow |
| --- | --- | --- |
| <u>*10*</u> | 19 | 19 |
| <u>*100*</u> | 166 | 43 |
| <u>*1000*</u> | 242 | 60 |
| <u>*5000*</u> | 322 | 64 |

> Starting at low values of $d=10$ perceptron and winnow produce the same number of mistakes. However as d increases we notice that perceptron’s mistakes reach up to 322 (at $d=5000$ ), while winnow has a much slower growth over the number of cumulative mistakes(64 at $d=5000$ ).
> 

$$
19 
\underbrace{\rightarrow}_{ \text{a difference of 147} } 
166 
\underbrace{\rightarrow }_{ \text{a difference of 76} }
242 
\underbrace{\rightarrow}_{ \text{a difference of 80} }
322 
\\
----------------------
\space \\

19 \underbrace{\rightarrow}_{ \text{a difference of 24} }
43  \underbrace{\rightarrow}_{ \text{a difference of 17} }
60 
\underbrace{\rightarrow}_{ \text{a difference of 4} }
64
$$

A single run with a fixed seed of 42 isn’t enough to define the performance of the algorithms. Therefore, multiple random seeds were used for the final analysis.

### Final Analysis

**The theoretical mistake upper bound is :** 

- $O(d)$                        for Perceptron
- $O (k\cdot \log{d})$          for Winnow,  but since $k=5$ is fixed we get $O (\log{d})$

<aside>
<img src="https://app.notion.com/icons/seed_lightgray.svg" alt="https://app.notion.com/icons/seed_lightgray.svg" width="40px" />

*The tables below describes the number of cumulative mistakes for each algorithm on different dimensions using <u>**random generated seeds**</u> over the span of 20 runs*

</aside>

Perceptron

---

| d | mean | std |
| --- | --- | --- |
| 10 | 16.6 | 5.2 |
| 100 | 100.3 | 8.0 |
| 1000 | 122.5 | 14.0 |
| 5000 | 129.0 | 11.5 |

Winnow

---

| d | mean | std |
| --- | --- | --- |
| 10 | 18.4 | 2.1 |
| 100 | 38.6 | 3.7 |
| 1000 | 56.8 | 4.6 |
| 5000 | 66.5 | 4.8 |

*The mean column of each table is used in this plot.*

![image.png](0912b670-d477-4a85-8fb1-14dbc2cf6a05.png)

The perceptron results are:

$$
16.6 \rightarrow 100.3 \rightarrow 122.5 \rightarrow 129.0.
$$

The perceptron worst case upper bound is $O(d)$ , that means for some constant $C$  the number of cumulative mistakes  $M$ will follow this formula

$$
M \le C\cdot d  \space \space \Rightarrow \space \space \frac{M}{d} \le C
$$

Lets calculate for $M = [16.6 ,100.3, 122.5 ,129.0]$ and $d=[ 10 , 100 , 1000 , 5000]$ 

$$
\frac{16.6}{10} \approx 1.66 \le C
\\ \ \\

\frac{100.3}{100} \approx 1.00 \le C \\ \ \\

\frac{122.5}{1000} \approx 0.12 \le C \\ \ \\

\frac{129}{5000} \approx 0.02 \le C

$$

The number of mistakes for the  perceptron increases as the dimensions grow, but as we can see it is much slower that the theoretical upper bound $O(d)$. Since the theoretical bound represents a worst case scenario the algorithm is still consistent with it.

---

The Winnow results are : 

$$
18.4 \rightarrow 38.6 \rightarrow 56.8 \rightarrow 66.5
$$

The winnow worst case upper bound is $O(k\log{d})$ , that means for some constant $C$  the number of cumulative mistakes  $M$ will follow this formula

$$
M \le C\cdot k\log{d}  \space \space \Rightarrow \space \space \frac{M}{k\log{d}} \le C
\space \space \Rightarrow \space \space \frac{M}{5\log{d}} \le C
$$

Lets calculate for $M = [18.4 ,38.6, 56.8 ,66.5]$ , $d=[ 10 , 100 , 1000 , 5000]$ and $\log =\ln$ 

$$
\frac{18.4}{5\ln{10}} \approx 1.60 \le C
\\ \ \\

\frac{38.6}{5\ln{100}} \approx 1.68 \le C \\ \ \\

\frac{56.8}{5\ln{1000}} \approx 1.64 \le C \\ \ \\

\frac{66.5}{5\ln{5000}} \approx 1.56 \le C

$$

The results for the winnow generally stable following the theoretical upper bound rule for some  $C$. This means that the number of mistakes increases slowly as the dimensions increase.<img width="1254" height="581" alt="0912b670-d477-4a85-8fb1-14dbc2cf6a05" src="https://github.com/user-attachments/assets/2c0ecc91-bcc0-4076-a746-addbcd470046" />
