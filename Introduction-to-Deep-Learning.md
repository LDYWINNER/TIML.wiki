## What is Neural Network?
![스크린샷 2023-06-20 오후 1 12 42](https://github.com/LDYWINNER/TIML/assets/79012707/70cf716a-a758-44dd-a078-bacd9ece64c9)
- Neuron implements the function(neural network)
- This function which is often seen in DL is called ReLU function
    - stands for “Rectified Linear Units”
    - rectify means taking max of 0
        - “taking max of 0” means max(0, x): if x ≥ 0, x = x but if x < 0, x = 0
- size(x) → neuron → price(y) is a neural network
![스크린샷 2023-06-20 오후 1 27 23](https://github.com/LDYWINNER/TIML/assets/79012707/f5b77520-a724-4eff-9fe6-b06b458f291b)
- family size, walkability, school quality helps you predict the price
- x is all of the 4 inputs: size, number of bedrooms, zip code, wealth
- y is the price which I am trying to predict
- By stacking together a few of the single neurons or the simple predictors, we now have larger neural network
![스크린샷 2023-06-20 오후 1 32 08](https://github.com/LDYWINNER/TIML/assets/79012707/f7bd0e9a-f395-48cf-a34f-9275dba209e9)
- We put only the inputs and the middle neurons will generate by itself and eventually predict y(price)
- the middle neurons are called “hidden units” of the neural network that each of them takes its inputs all 4 input features
    - NN decides whatever you want the neuron(node) to be but we will give you all 4 input features to compute whatever you want
- Given enough training examples with both x and y (x, y), neural networks are remarkably good at figuring out functions that accurately map from x to y
- x1, x2, x3, x4 is called the “input layer”

- Supervised Learning with Neural Network?
    - Supervised Learning: we have some input x and we want to learn a function mapping to some output y
    - ![스크린샷 2023-06-20 오후 1 53 58](https://github.com/LDYWINNER/TIML/assets/79012707/400fcc61-1dc2-4383-9fbc-84006eb5e3ee)



