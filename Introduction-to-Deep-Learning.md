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
    ![스크린샷 2023-06-20 오후 1 53 58](https://github.com/LDYWINNER/TIML/assets/79012707/400fcc61-1dc2-4383-9fbc-84006eb5e3ee)
    - Each applications has a specific NN that works well for them
        - Real Estate, Online Advertising: Standard NN
        - Image application: CNN
        - Sequence data: RNN (Recurrent Neural Network) - good for one-dimensional sequence data that perhaps has a temporal component
            - audio is played out over time, so audio is most naturally represented as a one-dimensional time series or as a one-dimensional temporal sequence
            - language is also most naturally represented as sequence data - so more complex versions of RNNs are often used for these applications
        - More complex applications such as Autonomous driving: Custom / Complex / Hybrid NN architecture
- Structured Data vs. Unstructured Data
    - Structured data: basically databases of data
        - each of the features such as size of the house has a very well defined meaning
    - Unstructured data:
        - audio, images, text, etc
            - the features might be the pixel values in an image or the individual words in a piece of text
            - Deep Learning(NN) made it much better for the computers to interpret unstructured data compared to several years ago

- Why is Deep Learning taking off?
    - = why is DL suddenly working so well?
    ![스크린샷 2023-06-20 오후 3 06 28](https://github.com/LDYWINNER/TIML/assets/79012707/cc72a1d4-acdd-47c0-b68f-21acefe244fb)
    - In order to achieve high level performance, we need:
        1. be able to train a big enough neural network in order to take advantage of the huge amount of data
        2. A lot of data
    - “Scale has been driving DL progress”
        - Scale:
            1. Size of the NN: a lof of hidden units, a lot of parameters, a lot of connections
            2. Scale of the data
    - x axis: “Amount of data” means labelled data
    - m = size of my training sets / number of training examples
    - In the regime of smaller training sets, the relative ordering of the algorithms is actually not well defined. So if we don’t have a lot of training data, it is often up to your skill at hand engineering features that determines the performance.
    - So it is quite possible that someone training an SVM(Support Vector Machine - traditional learning algorithm) is more motivated to hand engineering features and someone training even larger NN maybe in the small training set regime, the SVM could do better.
    - So in the region to the left of the figure, the relative ordering is not well defined and performance depends much more on your skill at engineering features and other details of the algorithms.
    - However, in the large training sets regime, large NN is dominating
    ![스크린샷 2023-06-20 오후 3 35 21](https://github.com/LDYWINNER/TIML/assets/79012707/b7d97bb7-f816-4625-8432-435110d96bda)
    - Algorithmic innovation: sigmoid func(has gradient 0 point that the learning speed becomes really slow) → ReLU func
        - innovation for faster computation
    ![스크린샷 2023-06-20 오후 3 39 45](https://github.com/LDYWINNER/TIML/assets/79012707/c9499a68-46e8-4ba4-8b80-634787bc98a4)
    - The reason why fast computation is important
        - process of training NN is very iterative
