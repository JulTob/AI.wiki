# Understanding Perceptrons and Neural Networks

[<img 
src="http://img.youtube.com/vi/bxe2T-V8XRs/0.jpg" 
alt="NN" 
 width="200" 
align="right">
](https://youtu.be/bxe2T-V8XRs)

---

A $\color{lime}Perceptrons$ 
can be viewed as the fundamental building block of 
$\color{gold}\text{Neural Networks}$
, much like biological neurons are in the brain.

$\color{lime}Perceptrons$ 
involve a single layer in a 
$\color{gold}\text{NN}$
that **linearly** connects various 
$\color{aqua}inputs$ 
to a binary 
$\color{tomato}output$
. 

However, it lacks hidden layers and can only function as a linear classifier.

By grouping together multiple 
$\color{lime}Perceptrons$ 
, hidden layers can be introduced to form a non-linear classifier, enabling more complex mappings (XOR and AND gates).

One single-layer $\color{lime}Perceptrons$ cannot separately map multiple inputs to multiple outputs. 

```mermaid
graph LR
    subgraph Input
        A@{ shape: hex, label: "Input" }
        style Input fill:blue,stroke:Cyan,stroke-width:2px
        A
    end
    subgraph Perceptron
        style Perceptron fill:green,stroke:#0F0,stroke-width:2px
        B((Neuron 1))
        C((Neuron 2))
        D((Neuron 3))
        E((Neuron 4))
    end
    subgraph Output
        style Output fill:darkred,stroke:tomato,stroke-width:2px
        F(((Output)))
    end
    A -->|Weights| B
    A -->|Weights| C
    A -->|Weights| D
    A -->|Weights| E
    linkStyle 0,1,2,3 stroke:aqua,stroke-width:2px,color:Aquamarine


    B -->|＋| F
    C -->|＋| F
    D -->|＋| F
    E -->|＋| F
    linkStyle 4,5,6,7 stroke:orange,stroke-width:2px,color:darkorange
```

## Setting Up the Perceptron Model

To better understand Perceptrons, we will construct one capable of making a prediction from an Input vector of 1s and 0s. We will use 7 input vectors for training.

We definitely want to give it something it hasn’t seen before to make sure that it has learned what we intended it to learn!

Let’s go ahead and start some of our programming as we move along. Open up your go-to text editor, create a new Python 3 file, and let’s add our favorite library; `NumPy`. This is the most popular choice for linear algebra operations.

```py
import numpy as np
```

Now we can create our training set of **Inputs** and corresponding **Outputs**.

```py
ts_inputs = np.array([[0,0,1,0],
                      [1,1,1,0],
                      [1,0,1,1],
                      [0,1,1,1],
                      [0,1,0,1],
                      [1,1,1,1],
                      [0,0,0,0]])

ts_outputs = np.array([[0,1,1,0,0,1,0]]).T
  # The outputs are transposed to align with matrix operations needed later.
```
 
### Understanding Perceptron Weights

Each Neuron is connected to another via Synapses, each of which has an associated weight. In our Perceptron, every Input Neuron is linked to the Output Neuron through these weights.

Now, let’s create a class where we can we can construct our **Perceptron**.

```py
class Perceptron():
   def __init__(self):
        self.synapse_weights = np.random.rand(4,1)
```
Initially, the weights are randomized, but they will be fine-tuned through back-propagation.

Great!

Weights will vary each time you run your code (without a seed), but all we need to worry about is give it a starting value and let it go from there. As the **Perceptron** “learns”, it will adjust these values. So as the **Inputs** are fed into the network, they will undergo a simple vector (dot) product that really just follows the formula below:

```math
∑_i w_i · x_i
```
- $w$ represents synaptic weights,
- $x$ represents input values.

```mermaid
graph TD
    subgraph Input
        A@{ shape: hex, label: "1"}
        B@{ shape: hex, label: "0" }
        C@{ shape: hex, label: "1" }
        D@{ shape: hex, label: "1" }
        style Input fill:blue,stroke:Cyan,stroke-width:2px
        A
        B
        C
        D
    end
    subgraph Output
        style Output fill:darkred,stroke:tomato,stroke-width:2px
        F@{ shape: dbl-circ, label: "1" }
    end
    A -->|0.34| F
    B -->|0.86| F
    C -->|0.12| F
    D -->|0.56| F
    linkStyle 0,1,2,3 stroke:lime,stroke-width:2px,color:Chartreuse

```

In the example above we randomly set the **Synapse** **Weighting** to:

* **0.34**  
* **0.86**  
* **0.12**  
* **0.56**

Each of those values represent a “strength” for our synapse. Since we will be using a random generator, the *initial* values will start somewhere between 0 and 1\. The larger the number, the more that specific **Synapse**, or path, is of importance. 

But how do we determine the value of the output?

## Defining the Activation Function

Next, let’s calculate the value of the **Output** layer by summing the product of each **Synapse’s Weight** by the **Input** **Value**.

```math
(0.34)(1) + (0.86)(0) + (0.12)(1) + (0.56)(1) = 1.02
```

An important concept at this point is understanding what the **Output** layer value of **1.02** represents. Currently, this arbitrary value represents how “activated” our neuron is. Since this is a binary classifier, we must determine a **threshold** to output either a **1** or **0**. Since we are creating this **Perceptron** from scratch, we could set this threshold to anything we want. For instance, we could hypothetically use the logic:

```py
For Classifier:
  if Input < 0.9, then: Output = 0
  if Input ≥ 0.9, then: Output = 1
```

There is no particular reason why I chose **0.9** in this case, but for our example above, applying this logic to our classifier *would* result in an output of **1**.

This is an example of a **Heaviside step** **function** **activation**. 

There are many reasons why this is not used, especially in a **NN** that utilizes **back-propagation** since a **Heaviside** **function** is not differentiable, so we must ultimately use a different function if we intend to use some form of **back-propagation**.

A better approach to quantifying our activation is to use a **Sigmoid** function. There are many other activation functions such as **Relu**, and **Tanh**, but for now we will just focus on the **Sigmoid** function to better understand how activation functions are used. First, let’s take a look at what the **Sigmoid** function looks like.

```math
𝜎(x) = \frac{1}{1+ℯ^{-x}}
```
```py
def sigmoid(self, x):
    return 1 / (1 + np.exp(-x))
```
```mermaid
---
config:
    xyChart:
        width: 900
        height: 600
    themeVariables:
        xyChart:
            titleColor: "#ff0000"
---
xychart-beta
    x-axis -10 --> 10
    y-axis -0.1 --> 1.1
    line [0.000045397868702434395, 0.00012339457598623172, 0.0003353501304664781, 0.0009110511944006454, 0.0024726231566347743, 0.0066928509242848554, 0.01798620996209156, 0.04742587317756678, 0.11920292202211755, 0.2689414213699951, 0.5, 0.7310585786300049, 0.8807970779778825, 0.9525741268224334, 0.9820137900379085, 0.9933071490757153, 0.9975273768433653, 0.9990889488055994, 0.9996646498695336, 0.9998766054240137 ]

```

Essentially the **Sigmoid** function just scrunches the entire real number line between **0** and **1**. In this case, if our **Output** layer results in a large number, the final **Output** will be close to **1** after it has passed through the **Sigmoid** function. There are a few reasons why this is very useful in **NN**s, but being able to differentiate this function and use it for **back-propagation** is very important. The **Sigmoid** function is also commonly used when outputting a probability is desired (which is exactly what we need for this project). In other words, it can be also be viewed as a quantitative way for your model to make a *guess* based on the final output. For now, let’s define our **Sigmoid** function in our code and we will revisit the concept of **back-propagation** shortly after.

```py
def sigmoid(self, x):

   return 1 / (1 + np.exp(-x))
```

Any input value, **x**, will return a value between **0** and **1**. Next, we will need to define the *derivative* of our **Sigmoid** function to use later for back-prop. You will occasionally see this function simplified differently, but for clarity I am leaving it in its full differentiated form.

```py
def sigmoid_deriv(self, x):
    return np.exp(-x)/((1 + np.exp(-x))**2)
```

## 🛤️ Training the Perceptron
Now, this brings us to the most important part of the program; the training function. 

```py
def train(self, inputs, real_outputs, its, lr):
   delta_weights = np.zeros((4,7))
   for iteration in (range(its)):
       # Forward Pass
       z = np.dot(inputs, self.syn_weights)
       activation = self.sigmoid(z)

       # Backward Pass
       for i in range(7):
           cost_prime = 2*(activation[i] - real_outputs[i])
           for n in range(4):
               delta_weights[n][i] = cost_prime * inputs[i][n] *         self.sigmoid_deriv(z[i])

   delta_avg = np.array([np.average(delta_weights, axis=1)]).T

   self.syn_weights -=  - delta_av * lr
```

The function ***train*** will take the parameters:

**inputs**; our input array defined above

**real_outputs**; the expected output array, also defined above

**its**; number of *iterations* to loop through

**lr**; learning rate

Having enough iterations is important so our **Perceptron** can adjust its weights using back-prop. Although it is important to note that there is a point of diminishing return and more complicated models can begin to overfit. Since that won’t be an issue for this project, I will save that concept for a future discussion. Learning rate can be best viewed as a factor for our back-prop as it adjusts the weights of the synapses. A learning rate that is too low can cause your model to take a long time to converge to the **global** minimum (this is what we want to achieve), while a learning rate that is too high can cause it to get stuck in a **local** minimum.

**delta\_weights** is initialized as an empty array to hold our calculated partial derivatives. These partial derivatives are a small change in the **Cost** to the change in **Synapse** **weighting**. We ultimately want to know how our **Cost** changes with respect to any changes in the **weights** that we make. Minimizing our **Cost** means that our model is correctly optimized.

**z;** simply the sum of products of the neuron input and synapse weighting that was shown in eq. 1 above.

**activation;** passes our calculated vector product through the **sigmoid** function.

At this point, our first ***forward pass*** has been completed. Now we can begin to understand what **back-propagation** (labeled as **backward pass** in the code above) entails and its importance to nearly all **NN**s.

### **Back-Propagation**

Neural networks, when viewed in a more abstract way, are essentially a very sophisticated way to fit a function. Knowing what this function is and using **back-propagation** to minimize the fitting error is known as **supervised** **learning**. Since in this project we know what our Output *should* be, we are implementing a very basic form of **supervised** **learning**. The **Cost** function (also referred to as the *loss* or *error*), is a quantitative measure of how well our model’s calculated parameters are fitting the function. A large **Cost** means that the ***error*** (difference) between the model’s **estimated** output, and the **real** output, is large. Deciding the best **Cost** function for your model is another deeper topic inside neural networks and optimization, but the easiest to implement and most common is least squares.

So what are trying to accomplish with **Back-propagation**? Well, when looking at our **Perceptron**, or even a deep **NN**, the only parameters that can be adjusted are the **synapse weighting**. In order to minimize our **Cost** function, we must tune all the weights to a specific value. **Back-propagation** is the technique used to optimally adjust these weights. More specifically, what we are doing is calculating a very small change in our **Cost** with respect to a very small change in **synapse** **weighting**, also referred to as the **gradient**. A larger **Cost** means that we should make a larger adjustment to our synapse weighting, while a lower cost means that we should *disproportionally* adjust that weighting less than the larger **Costs**. So how do we evaluate what these small changes should be? This is where we will need to use the chain-rule to unravel these partial derivatives. I will briefly explain these parameters, but for a more visual / in-depth lesson, I encourage you to watch [3Blue1Brown’s](https://www.youtube.com/watch?v=aircAruvnKk) video covering the topic. For now, I’ll do my best to explain this in words and concepts, rather than just presenting equations.

The gradient is comprised of 3 “nesting” equations that come about from the chain-rule. In this case, I have defined the first equation as the gradient itself that we want to solve for.

***Eq. 1** \= Change in **cost** with respect to the **weight** — this is what we want to know. Again, how much does our cost change given some change in the synapse weighting?*

***Eq. 2** \= Change in **z** with respect to the **weight**. — z is the vector product of the synapse weighting and neuron input.*

***Eq. 3** \= Change in model’s **estimated** **output** with respect to **z **— Estimated output is after **z** has been passed through the sigmoid function, so we need the derivative of the sigmoid function to solve for this.*

***Eq. 4** \= Change in the **cost** with respect to the change in the **estimated** **output** — This is the final partial derivative where the **cost** is just the least squares equation. (model’s estimated output — true output)²*

Now that we have our equations defined, we can evaluate what they are equal to after completing the partial derivative.

***Eq. 2** \= **Neuron Input;** partial derivative of **z**.*

***Eq. 3** \= Derivative of the **Sigmoid** Function evaluated for **z**.*

***Eq. 4** \= 2\*(model’s estimated output — true output)*

To finish up we can put all this together to find the gradient, or Eq. 1\.

*Eq. 1 \= (Eq. 2\) \* (Eq. 3\) \* (Eq. 4\)*

These equations are all used to evaluate the **back-propagation** and stored in the **delta\_weights** array in the code. At this point, the **back-propagation** has mostly been completed, however the we still need to average across the training samples. Referring to our code, we passed through **7** training samples. The **delta\_weights** array is averaged across axis=1, meaning that *each* synapse is averaged for all the training samples. This leaves a final array that we transpose, which now holds our final **gradient**. At this point you should give yourself a pat on the back since you have successfully implemented the **back-propagation** for this **Perceptron**. Keep in mind too, this concept scales up to all **NN**s and not just **Perceptrons**.

Now, the very last thing to do for our training is to actually adjust our **synapse weighting**. This is done on the very last line of the code above. Now you can also see where the **learning** **rate** is used and how it directly affects how quickly your synapse weights will be adjusted. I encourage you play around with different learning rates later to see how this affects your results. It may be hard to see at first, but you have actually created the most important part of the code so your model can now effectively learn on its own\! All we need to do at this point is feed it our training set and test it with data it hasn’t seen to verify it works. This part is the easiest and will only take a few more lines of code.

First we need to add our last function to allow us to evaluate our model’s predicted outputs given our inputs and the learned synapse weighting.

def results(self, inputs):

    return self.sigmoid(np.dot(inputs, self.syn\_weights))

Lastly, we can organize our **Input** and **Output** data and also setup a quick loop to see how well the model estimates the value of each test array. We will not only have it print the exact guess, but we will also round the values to the nearest integer (where we actually utilize the “probability” of our **Sigmoid** function discussed early) so an easier comparison can be made.

if \_\_name\_\_ \== "\_\_main\_\_":

   ts\_input \= np.array(\[\[0,0,1,0\],

                        \[1,1,1,0\],

                        \[1,0,1,1\],

                        \[0,1,1,1\],

                        \[0,1,0,1\],

                        \[1,1,1,1\],

                        \[0,0,0,0\]\])

   ts\_output \= np.array(\[\[0,1,1,0,0,1,0\]\]).T

   testing\_data \= np.array(\[\[0,1,1,0\],

                            \[0,0,0,1\],

                            \[0,1,0,0\],

                            \[1,0,0,1\],

                            \[1,0,0,0\],

                            \[1,1,0,0\],

                            \[1,0,1,0\]\])

   lr \= 10 **\# learning rate**

   steps \= 10000

   perceptron \= Perceptron() **\# initialize a perceptron**

   perceptron.train(ts\_input, ts\_output, steps, lr) **\# train the perceptron**

   results \= \[\]

   for x in (range(len(testing\_data))):

       run \= testing\_data\[x\]

       trial \= perceptron.results(run)

       results.append(trial.tolist())

   print("results")

   print(results)

   print(np.ravel(np.rint(results)))

Let’s also take a final look at our finished code just to have everything organized in one place.

import numpy as np

class Perceptron():

    def \_\_init\_\_(self):

        self.syn\_weights \= np.random.rand(4,1)

    def sigmoid(self, x):

        return (1 / (1 \+ np.exp(-x)))

    def sigmoid\_deriv(self, x):

        return np.exp(-x)/((1 \+ np.exp(-x))\*\*2)

    def train(self, inputs, real\_outputs, its, lr):

        delta\_weights \= np.zeros((4,7))

        for iteration in (range(its)):

            \# forward pass

            z \= np.dot(inputs, self.syn\_weights)

            activation \= self.sigmoid(z)

            \# back pass

            for i in range(7):

                cost \= (activation\[i\] \- real\_outputs\[i\])\*\*2

                cost\_prime \= 2\*(activation\[i\] \- real\_outputs\[i\])

                for n in range(4):

                    delta\_weights\[n\]\[i\] \= cost\_prime \* inputs\[i\]\[n\] \* self.sigmoid\_deriv(z\[i\])

            delta\_avg \= np.array(\[np.average(delta\_weights, axis=1)\]).T

            self.syn\_weights \= self.syn\_weights \- delta\_avg\*lr

    def results(self, inputs):

        return self.sigmoid(np.dot(inputs, self.syn\_weights))

if \_\_name\_\_ \== "\_\_main\_\_":

    ts\_input \= np.array(\[\[0,0,1,0\],

                         \[1,1,1,0\],

                         \[1,0,1,1\],

                         \[0,1,1,1\],

                         \[0,1,0,1\],

                         \[1,1,1,1\],

                         \[0,0,0,0\]\])

    ts\_output \= np.array(\[\[0,1,1,0,0,1,0\]\]).T \# First Value of Input \= output

    testing\_data \= np.array(\[\[0,1,1,0\],

                             \[0,0,0,1\],

                             \[0,1,0,0\],

                             \[1,0,0,1\],

                             \[1,0,0,0\],

                             \[1,1,0,0\],

                             \[1,0,1,0\]\])

    lr \= 10 \# Learning Rate

    steps \= 10000

    perceptron \= Perceptron() \# Initialize a perceptron

    perceptron.train(ts\_input, ts\_output, steps, lr) \# Train the perceptron

    results \= \[\]

    for x in (range(len(testing\_data))):

        run \= testing\_data\[x\]

        trial \= perceptron.results(run)

        results.append(trial.tolist())

    print("results")

    print(results)

    print(np.ravel(np.rint(results))) \# View rounded results

    print(perceptron.syn\_weights)

Running this code produces the results:

\[\[0.0007564708856385333\],

\[0.08235420468526547\],

\[0.08139689126074538\],

\[0.9999944571316298\],

\[0.9999995025522682\],

\[0.9999943860915601\],

\[0.9999417787642255\]\]

The expected **Output** values will never reach exactly **0** or **1** since they are passed through a **Sigmoid** function, however they are sufficiently close for this project and verify that our **NN** has learned what we intended\!

Viewing the rounded data produces:

\[0. 0\. 0\. 1\. 1\. 1\. 1.\]

This is exactly what we expect from our testing data\!

Lastly, printing our **Synapse** **Weights** serves as a final check to see that our weight is largest for the first **Synapse**.

\[\[**14.51402154**\]

\[-2.44671172\]

\[-4.76264833\]

\[-2.3876692 \]\]

So there you have it… a fully functional **Perceptron** that can effectively learn on its own\! Although this project won’t be solving any real world problems, it serves as an important model to help understand the fundamentals of **NN**s. At this point I encourage you to experiment with different testing values or training data. Some questions that could be good to start addressing might include:

*What is the minimum amount of training data that this model needs to sufficiently learn? Can you make adjustments to this code and **Optimize** the learning in fewer iterations? What if we use something other than a **Sigmoid** function to quantify our **Neuron** activation?*

---

## Training the Perceptron

The **training function** updates weights using back-propagation.

```python
def train(self, inputs, real_outputs, iterations, lr):
    delta_weights = np.zeros((4,7))
    for iteration in range(iterations):
        # Forward Pass
        z = np.dot(inputs, self.synapse_weights)
        activation = self.sigmoid(z)

        # Backward Pass
        for i in range(7):
            cost_prime = 2 * (activation[i] - real_outputs[i])
            for n in range(4):
                delta_weights[n][i] = cost_prime * inputs[i][n] * self.sigmoid_deriv(z[i])

        delta_avg = np.array([np.average(delta_weights, axis=1)]).T
        self.synapse_weights -= delta_avg * lr
```

The **learning rate (lr)** controls the step size of weight updates.

## Testing the Perceptron

Once trained, we test it on new data:

```python
def results(self, inputs):
    return self.sigmoid(np.dot(inputs, self.synapse_weights))
```

### Running the Model

```python
if __name__ == "__main__":
    ts_input = np.array([
        [0,0,1,0],
        [1,1,1,0],
        [1,0,1,1],
        [0,1,1,1],
        [0,1,0,1],
        [1,1,1,1],
        [0,0,0,0]
    ])

    ts_output = np.array([[0,1,1,0,0,1,0]]).T
    testing_data = np.array([
        [0,1,1,0],
        [0,0,0,1],
        [0,1,0,0],
        [1,0,0,1],
        [1,0,0,0],
        [1,1,0,0],
        [1,0,1,0]
    ])

    lr = 10
    steps = 10000

    perceptron = Perceptron()
    perceptron.train(ts_input, ts_output, steps, lr)

    results = [perceptron.results(x).tolist() for x in testing_data]
    print("Results:", np.ravel(np.rint(results)))
    print("Final Synapse Weights:", perceptron.synapse_weights)
```

## Summary

- **Perceptrons** are foundational in **Neural Networks**.
- Training involves **forward propagation** (prediction) and **back-propagation** (weight update).
- We use the **sigmoid activation function** for binary classification.
- The **learning rate** and **iterations** significantly impact training efficiency.
- Testing on new data confirms learning success.

## Further Exploration

Try experimenting with:

- Different activation functions (**ReLU**, **Tanh**)
- Adjusting **learning rate** and **iterations**
- Expanding to **multi-layer networks**




---
If you want to learn more about how **Neural** **Networks** work then I strongly encourage you to explore more and see if you can expand on this project\! I’ve linked some great resources below that have been a lot of help for me.



 