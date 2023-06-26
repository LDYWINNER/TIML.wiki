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

- Gradient Descent
