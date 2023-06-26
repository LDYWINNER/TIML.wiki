## Binary Classification
- We can loop over the entire training set without using an explicit for loop
- When we organize the computation of a NN, usually we have what is called a ‘forward pass’ or ‘forward propagation step’ followed by a ‘backward pass’ or ‘backward propagation step’
    
- Logistic Regression: an algorithm for binary classification

    <img width="750" alt="스크린샷 2023-06-20 오후 6 47 47" src="https://github.com/LDYWINNER/TIML/assets/79012707/99ed3cda-3184-4b8f-bcd3-e0247a1b3e2c"></img>

    - We want to output a label(y) to recognize this image as either being a cat(1) or not (0)

    <img width="277" alt="스크린샷 2023-06-20 오후 6 50 09" src="https://github.com/LDYWINNER/TIML/assets/79012707/1bcbd268-74d9-468c-9c72-456216390906"></img>

    - HOW an image is represented in a computer
        - To store an image, the computer stores 3 separate matrices corresponding to the red, green, and blue color channels of this image
        - Ex) If the image is 64x64 pixel, we have 3 64 by 64 matricies corresponding to the red, green, and blue pixel intensity values for the image

    <img width="648" alt="스크린샷 2023-06-20 오후 6 58 01" src="https://github.com/LDYWINNER/TIML/assets/79012707/6d96aff3-338a-4540-9aeb-99170797634a"></img>

    - To turn this pixel intensity values into a feature vector, we should unroll all of these pixel values into an input feature vector x
        - define a feature vector x corresponding to this image
            - a column with all the pixel intensity values from red, green, blue matrices in order
        - nx(sometimes just n) represents the dimension of the input feature vector x
- In binary classification, our goal is to learn a classifier that can input an image represented by this feature vector x and predict whether the corresponding label y is 1 or 0


<img width="608" alt="스크린샷 2023-06-20 오후 7 14 56" src="https://github.com/LDYWINNER/TIML/assets/79012707/a6fa785a-2dd3-4f4e-a700-cd0717352c1b"></img>

- HOW to group the training examples, input x, into matrix
- A single training example is represented by a pair, (x, y), where x is an x-dimensional feature vector and y, the label, is either 0 or 1
- m is the number of training set which can be represented also by mtrain
- mtest denotes the number of test examples
- matrix X that has m columns, where m is the number of train examples, and the height of X is nx
- python command for finding the shape of the matrix: `x.shape`
    - means it is an nx by m dimensional matrix

<img width="257" alt="스크린샷 2023-06-20 오후 7 17 37" src="https://github.com/LDYWINNER/TIML/assets/79012707/767c3cf6-0956-4bd1-8718-48ccf58ec20c"></img>
- How to group y?
    - turns out that to make the implementation of a NN easier, it would be convenient to also stack Y in columns.
    - matrix Y will be a 1 by m dimensional matrix

## Logistic Regression
- a learning algorithm that we use when the output labels y in a supervised learning problem are all either 0 or 1, so for binary classification problems

<img width="699" alt="스크린샷 2023-06-20 오후 8 24 53" src="https://github.com/LDYWINNER/TIML/assets/79012707/20341e04-69b9-4637-9a2f-1442850e4dc4"></img>

- Given an input feature vector x corresponding to an image that we want to recognize as either a cat or not a cat picture, we want an algorithm that can output a prediction, which we call y hat, my estimate of y
- More formally, we want the y hat to be the probability of the chance that y is equal to 1 given the input features x
- Given that the parameters of logistic regression is w, which is also an x dimensional vector, together with b, which is just a real number
- So given an input x and the parameters w and b, how do we generate the output y hat?
- In the case of linear regression, we can estimate y hat with wT(w transpose)x + b
    - Not a good estimate because since it is a binary classification, the estimate should be between 0 and 1
        - it is difficult to enforce that because w transpose x can be much bigger than 1 or it can even be negative
- Therefore, we make the linear regression inside the sigmoid function (sigmoid function applied to this quantity)
- So when we implement logistic regression, our job is to try to learn parameters w and b so that y hat becomes a good estimate of the chance of y being equal to 1

- When we program NN, we will usually keep the parameter w and b separate because it is easier. However, below is the another possible notation
<img width="258" alt="스크린샷 2023-06-20 오후 8 30 18" src="https://github.com/LDYWINNER/TIML/assets/79012707/05e2d32c-245a-42dd-82c5-efddcb5af507"></img>

## Logistic Regression Cost Function
- To train the parameters w and b of the logistic regression model, we need to define a cost function

<img width="741" alt="스크린샷 2023-06-20 오후 8 43 55" src="https://github.com/LDYWINNER/TIML/assets/79012707/dae1f271-e567-4390-a839-c2a78bc9df4e"></img>

- To learn parameters for our model, we are given a training set of m training examples
- Notation of x(i) is called “superscript i in parenthesis”

<img width="739" alt="스크린샷 2023-06-20 오후 9 15 18" src="https://github.com/LDYWINNER/TIML/assets/79012707/dd387a07-ab6a-46fc-bed4-ac0d20fe15fa"></img>

- Loss(error) function:
    - an error function we can use to measure how well our algorithm is doing
    - One thing we could do is defining the loss when our algorithm outputs y hat and the true label is y to be maybe the square error or one half a square error
        - People usually don’t do this because when you come to learn the parameters, you find that the optimization problem becomes non convex
        - So we end up with optimization problem, you’re with multiple local optima
        - so great in descent, may not find a global optima
    - this function L called the loss function is the one we need to define to measure how good our output y hat is when the true label is y
    - What we actually use in logistic regression is shown above in green letter
        - It is defined with respect to a single training example
        - It measures how well you are doing on a single training example
- Cost function J:
    - measures how well you are doing on the entire training set
    - just taking average out of all the loss functions
- Loss function: applied to just a single training example vs. Cost function: cost of the parameters
- SO in training the logistic regression model, we are going to try to find parameters w and b that minimize the overall cost function J.

## Gradient Descent
![스크린샷 2023-06-21 오전 12 04 48](https://github.com/LDYWINNER/TIML/assets/79012707/aeb6f90f-a2d9-4933-889e-187a921b00a3)
- Gradient Descent algorithm used to train or to learn the paraemters w on our training set
    - We want to find w, b that minimizes J(w, b)
- w could be higher dimensional but just for plotting the diagram, illustrated w as a single number as well as b
- Cost function J(w, b) is then some surface above these horizontal axes w and b
- So the height of the surface represents the value of J
- This particular cost function J is a convex function
- So it’s just a single big bowl which means it illustrates a big U shape, opposed to non-convex function that illustrates a wave shape
- non-convex function has lots of different local optimal (극소?)
- Since our cost function at the image J(w, b) is a convex function, this is one of the huge reasons why we use this particular cost function J for logistic regression


![스크린샷 2023-06-21 오전 12 26 36](https://github.com/LDYWINNER/TIML/assets/79012707/36d16d34-7f0a-4467-9f29-dbf10b48f57f)
- So to find a good value for the parameters, what we will do is initialize w and b to some initial value
- And for logistic regression, almost any intialization method works
    - Usually we initialize the values of 0
    - Random initialization also works but people usually don’t do that for logistic regression
- Because this function is convex, no matter where you intialize, you should get to the same point or roughly the same point
- What gradient descent does is it starts at that initial point and then takes a step in the steepest downhill direction
    - Each step is one iteration of gradient descent
- After the iterations, we are aiming to converge to the global optimum


![스크린샷 2023-06-21 오전 12 53 09](https://github.com/LDYWINNER/TIML/assets/79012707/67e9d5b3-d7ba-4dbc-98fa-70b4dddb9c35)
- Ignore b just to make this one dimensional plot instead of a higher dimensional plot
- Then, it repeatedly updates the value w(:= means update) until the algorithm converges
    - alpha: learning rate
        - controls how big a step we take on each iteration
    - derivative of J(w) / derivative of w: represented by `dw` in code variable name
        - basically the update of the change you want to make to the parameters w

![스크린샷 2023-06-21 오전 12 59 10](https://github.com/LDYWINNER/TIML/assets/79012707/4e8a9d46-36af-4a1e-908c-6638f442c350)
- The definition of a derivative is the slope of a function at the point
- If the w is on the positive side(If we start off with a large value of w), the slope will be positive which makes alpha * slope positive and eventually taking a tep to the left.
    - So the gradient descent will make the algorithm slowly decrease the parameter w
- If the w is on the negative side(If we start off with a small value of w), the slope will be negative which makes alpha * slope negative and eventually taking a tep to the right.
    - So the gradient descent will make the algorithm slowly increase the parameter w
- Whether we start from a big w or a small w, gradient descent will make us move towards the global minimum

![스크린샷 2023-06-21 오전 1 02 19](https://github.com/LDYWINNER/TIML/assets/79012707/570b73eb-6817-49b2-9652-79984a7404d8)
- This was only an example for J(w) and with J(w, b) overall mechanism is the same
- We are measuring the slope of the function with respect to one of the variables

![스크린샷 2023-06-21 오전 1 03 10](https://github.com/LDYWINNER/TIML/assets/79012707/9a1387a0-f4f1-4d9a-81b3-55c58b0c5f86)
- Just another notation for writing derivatives
- No need to remember
    - If it is a derivative of more than one variable, we use that symbol, which is called “partial derivative”

## Derivatives 
- Conclusion
    1. The derivative of a function just means the slope of the function
    2. The slope of a function can be different at different points on the function

## Computation Graph
- Computation of a NN are organized in terms of a forward pass(forward propagation step), in which we compute the output of the neural network, followed by a backward pass(back propagation step), which we use to compute gradients or compute derivatives
- The computation graphs explains why it is organized in this way

![스크린샷 2023-06-21 오후 7 49 15](https://github.com/LDYWINNER/TIML/assets/79012707/ab1b8910-3867-4027-aaef-765002a2e3c8)
- the computation graph comes in handy when there is some distinguished or some special output variable, such as J in this case, that we want to optimize
    - the graph organizes a computation with left-to-right computation
- And in the case of a logistic regression, J is of course the cost function that we are trying to minimize
- In order to compute derivatives, there will be a right-to-left pass

## Derivatives with a Computation Graph
![스크린샷 2023-06-21 오후 8 20 04](https://github.com/LDYWINNER/TIML/assets/79012707/719d6cf6-2cd8-4f8e-8c02-f08ab157821e)
- If we want to compute the derivative of this final output variable, which usually is a variable we care most about (J), with respect to v, then we’ve done one step of back propagation

![스크린샷 2023-06-21 오후 8 20 04](https://github.com/LDYWINNER/TIML/assets/79012707/e4df2757-9795-4d32-83d4-d46f2aeb98d0)
- chain rule in calculus
- when we are writing codes to implement back propagation, there will usually be some final output variable that you really care about
    - A lot of computations will be computing the derivative of the final output variable, J in this case, with various intermediate variables such as a, b, c, u or v
        - d finaloutputvar / d anyothervar
        - we use `danyothervar` in code
            - `dv` for dj/dv for example

![스크린샷 2023-06-21 오후 9 07 20](https://github.com/LDYWINNER/TIML/assets/79012707/7c3055a2-756d-4a1e-9d16-761196116ad2)
- du

![스크린샷 2023-06-21 오후 9 28 54](https://github.com/LDYWINNER/TIML/assets/79012707/6a074468-dc58-4e8f-8f87-4f82613d543c)
- db
- The most efficient way to compute derivatives is through a right-to-left computation

## Logistic Regression Gradient Descent
- How to compute derivatives for implementing gradient descent for logistic regression
![스크린샷 2023-06-21 오후 10 30 06](https://github.com/LDYWINNER/TIML/assets/79012707/efdc7a1a-bf45-46c2-89cc-255e7a9beac2)
- two features: x1, x2
- In logistic regression, what we want to do is to modify the parameters, w and b, in order to reduce the loss, L(a, y)

![스크린샷 2023-06-21 오후 11 15 42](https://github.com/LDYWINNER/TIML/assets/79012707/c9377f8c-4ef8-4089-9049-2c9fbccbb86e)
- Computing derivatives with respect to the loss L
- computing dw1

    ![스크린샷 2023-06-21 오후 11 01 00](https://github.com/LDYWINNER/TIML/assets/79012707/ef5d73a7-6c61-4e6b-92a2-f2c6b42e1888)

## Gradient Descent on m Examples
![스크린샷 2023-06-21 오후 11 30 37](https://github.com/LDYWINNER/TIML/assets/79012707/32292a40-74f6-4a54-a888-8405d1910d32)

![스크린샷 2023-06-21 오후 11 54 12](https://github.com/LDYWINNER/TIML/assets/79012707/7dc51be1-4787-4658-9098-25c0c19336a3)
- Assuming it has only 2 features
- Wrapping this up into a concrete algorithm until when we should implement logistic regression with gradient descent working
    1. Initialize J = 0, dw1 = 0, dw2 = 0, db = 0
    2. Use a for loop over the training set and compute the derivative with respect to each training example and then add them up
- Everything on this slide implements just one single step of gradient descent so we should repeat this loop multiple times to make multiple steps of gradient descent
- Weakness implementing logistic regression this way
    - we need 2 for loops
        1. First for loop for looping over the m training examples and Second one for loop looping over all the features (w1, w2, …)
        2. Vectorization technique is used for this problem
            1. allows us to get rid of these explicit for loops


