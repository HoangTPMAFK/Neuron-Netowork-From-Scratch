import numpy as np

class NeuronNetwork:
    def __init__(self, layer_dims: list, learning_rate=0.1, activation='relu', optimization='sgd', beta=0.9, beta2=0.999, nesterov_enable=False, epsilon=1e-8, keep_prob=1.0):
        self.layer_dims = layer_dims
        self.learning_rate = learning_rate
        self.activation = activation
        self.optimization = optimization
        self.beta = beta
        self.beta2 = beta2
        self.nesterov_enable = nesterov_enable
        self.epsilon = epsilon
        self.keep_prob = keep_prob

    def softmax(self, Z):
        expZ = np.exp(Z)
        epsilon = 1e-8
        return expZ/(np.sum(expZ, 0) + epsilon)
    
    def relu(self, Z):
        return np.maximum(0, Z)
    
    def sigmoid(self, Z):
        return 1/(1+np.exp(-Z))
    
    def tanh(self, Z):
        return np.tanh(Z)
    
    def derivative_relu(self, Z):
        return np.array(Z > 0, dtype='float')
    
    def derivative_sigmoid(self, Z):
        s = self.sigmoid(Z)
        return s*(1-s)
    
    def derivative_tanh(self, Z):
        return 1 - np.power(self.tanh(Z), 2)
    
    def initialize_parameters(self, layer_dims, seed=42):
        np.random.seed(seed)
        parameters = {}
        L = len(layer_dims)
        for l in range(1, L):
            parameters["W" + str(l)] = np.random.randn(layer_dims[l], layer_dims[l-1]) / np.sqrt(layer_dims[l - 1])
            parameters["b" + str(l)] = np.zeros((layer_dims[l], 1))
        return parameters
    
    def initialize_cache(self, parameters):
        cache = {}
        L = len(parameters) // 2
        for l in range(1, L + 1):
            cache["dW" + str(l)] = np.zeros_like(parameters["W" + str(l)])
            cache["db" + str(l)] = np.zeros_like(parameters["b" + str(l)])
        return cache
    
    def initialize_adam(self, parameters):
        m = {}
        v = {}
        L = len(parameters) // 2
        for l in range(1, L + 1):
            m["dW" + str(l)] = np.zeros_like(parameters["W" + str(l)])
            m["db" + str(l)] = np.zeros_like(parameters["b" + str(l)])
            v["dW" + str(l)] = np.zeros_like(parameters["W" + str(l)])
            v["db" + str(l)] = np.zeros_like(parameters["b" + str(l)])
        return m, v

    def forward_propagation(self, X, parameters, activation='relu'):
        forward_cache = {}
        L = len(parameters) // 2
        forward_cache["A0"] = X

        for l in range(1, L):
            forward_cache["Z" + str(l)] = parameters["W" + str(l)].dot(forward_cache["A" + str(l - 1)]) + parameters["b" + str(l)]
            if activation == 'relu':
                A = self.relu(forward_cache["Z" + str(l)])
            elif activation == 'sigmoid':
                A = self.sigmoid(forward_cache["Z" + str(l)])
            elif activation == 'tanh':
                A = self.tanh(forward_cache["Z" + str(l)])
            if self.keep_prob < 1.0:
                D = np.random.rand(*A.shape) < self.keep_prob
                A = A * D / self.keep_prob
                forward_cache["D" + str(l)] = D
            forward_cache["A" + str(l)] = A
        forward_cache["Z" + str(L)] = parameters["W" + str(L)].dot(forward_cache["A" + str(L - 1)]) + parameters["b" + str(L)]
        if forward_cache["Z" + str(L)].shape[0] == 1:
            forward_cache["A" + str(L)]  = self.sigmoid(forward_cache["Z" + str(L)])
        else:
            forward_cache["A" + str(L)]  = self.softmax(forward_cache["Z" + str(L)])
        AL = forward_cache["A" + str(L)]
        return forward_cache, AL

    def compute_cost(self, AL, Y):
        m = Y.shape[1]
        if Y.shape[0] == 1:
            cost = (1./m) * (-np.dot(Y, np.log(AL).T) - np.dot(1 - Y, np.log(1 - AL).T))
        else:
            cost = - (1./m) * np.sum(Y * np.log(AL))
        cost = np.squeeze(cost)
        return cost
    
    def backpropagation(self, AL, Y, parameters, forward_cache, activation='relu'):
        grads = {}
        L = len(parameters) // 2
        m = AL.shape[1]
        grads["dZ" + str(L)] = AL - Y
        grads["dW" + str(L)] = (1/m) * np.dot(grads["dZ" + str(L)], forward_cache["A" + str(L - 1)].T)
        grads["db" + str(L)] = (1/m) * np.sum(grads["dZ" + str(L)], axis=1, keepdims=True)
        for l in range(L - 1, 0, -1):
            dA = np.dot(parameters["W" + str(l + 1)].T, grads["dZ" + str(l + 1)])
            if self.keep_prob < 1.0:
                dA = dA * forward_cache["D" + str(l)] / self.keep_prob
            if activation == 'relu':
                grads["dZ" + str(l)] = dA * self.derivative_relu(forward_cache["Z" + str(l)])
            elif activation == 'tanh':
                grads["dZ" + str(l)] = dA * self.derivative_tanh(forward_cache["Z" + str(l)])
            elif activation == 'sigmoid':
                grads["dZ" + str(l)] = dA * self.derivative_sigmoid(forward_cache["Z" + str(l)])
            grads["dW" + str(l)] = (1/m) * np.dot(grads["dZ" + str(l)], forward_cache["A" + str(l - 1)].T)
            grads["db" + str(l)] = (1/m) * np.sum(grads["dZ" + str(l)], axis=1, keepdims=True)
        return grads
    
    def update_parameters_sgd_with_momentum(self, parameters, grads, learning_rate, velocity, beta=0.9):
        L = len(parameters) // 2
        for l in range(1, L + 1):
            velocity["dW" + str(l)] = velocity["dW" + str(l)] * beta + (1 - beta) * grads["dW" + str(l)]
            velocity["db" + str(l)] = velocity["db" + str(l)] * beta + (1 - beta) * grads["db" + str(l)]
            parameters["W" + str(l)] = parameters["W" + str(l)] - learning_rate * velocity["dW" + str(l)]
            parameters["b" + str(l)] = parameters["b" + str(l)] - learning_rate * velocity["db" + str(l)]
        return parameters, velocity
    
    def update_parameters_sgd_with_nesterov_momentum(self, parameters, grads, lr, velocity, beta=0.99):
        L = len(parameters)//2
        for l in range(1, L+1):
            velocity["dW"+str(l)] = beta * velocity["dW"+str(l)] + grads["dW"+str(l)]
            velocity["db"+str(l)] = beta * velocity["db"+str(l)] + grads["db"+str(l)]

            parameters["W"+str(l)] -= lr * (grads["dW"+str(l)] + beta * velocity["dW"+str(l)])
            parameters["b"+str(l)] -= lr * (grads["db"+str(l)] + beta * velocity["db"+str(l)])
        return parameters, velocity


    def update_parameters_sgd(self, parameters, grads, learning_rate):
        L = len(parameters) // 2
        for l in range(1, L + 1):
            parameters["W" + str(l)] = parameters["W" + str(l)] - learning_rate * grads["dW" + str(l)]
            parameters["b" + str(l)] = parameters["b" + str(l)] - learning_rate * grads["db" + str(l)]
        return parameters

    def update_parameters_adagrad(self, parameters, grads, lr, cache, epsilon=1e-8):
        L = len(parameters) // 2
        for l in range(1, L + 1):
            cache["dW" + str(l)] += grads["dW" + str(l)] ** 2
            cache["db" + str(l)] += grads["db" + str(l)] ** 2
            parameters["W" + str(l)] -= lr * grads["dW" + str(l)] / np.sqrt(cache["dW" + str(l)] + epsilon) 
            parameters["b" + str(l)] -= lr * grads["db" + str(l)] / np.sqrt(cache["db" + str(l)] + epsilon)
        return parameters, cache
    
    def update_parameters_rmsprop(self, parameters, grads, lr, cache, beta=0.9, epsilon=1e-8):
        L = len(parameters) // 2
        for l in range(1, L + 1):
            cache["dW" + str(l)] = beta * cache["dW" + str(l)] + (1 - beta) * (grads["dW" + str(l)] ** 2)
            cache["db" + str(l)] = beta * cache["db" + str(l)] + (1 - beta) * (grads["db" + str(l)] ** 2)
            parameters["W" + str(l)] -= lr * grads["dW" + str(l)] / np.sqrt(cache["dW" + str(l)] + epsilon) 
            parameters["b" + str(l)] -= lr * grads["db" + str(l)] / np.sqrt(cache["db" + str(l)] + epsilon)
        return parameters, cache
    
    def update_parameters_adam(self, parameters, grads, lr, m, v, t, beta1=0.9, beta2=0.999, epsilon=1e-8):
        m_corrected = {}
        v_corrected = {}
        L = len(parameters) // 2
        for l in range(1, L + 1):
            m["dW" + str(l)] = beta1 * m["dW" + str(l)] + (1 - beta1) * grads["dW" + str(l)]
            m["db" + str(l)] = beta1 * m["db" + str(l)] + (1 - beta1) * grads["db" + str(l)]
            v["dW" + str(l)] = beta2 * v["dW" + str(l)] + (1 - beta2) * (grads["dW" + str(l)] ** 2)
            v["db" + str(l)] = beta2 * v["db" + str(l)] + (1 - beta2) * (grads["db" + str(l)] ** 2)
            m_corrected["dW" + str(l)] = m["dW" + str(l)] / (1 - beta1 ** t)
            m_corrected["db" + str(l)] = m["db" + str(l)] / (1 - beta1 ** t)
            v_corrected["dW" + str(l)] = v["dW" + str(l)] / (1 - beta2 ** t)
            v_corrected["db" + str(l)] = v["db" + str(l)] / (1 - beta2 ** t)
            parameters["W" + str(l)] = parameters["W" + str(l)] - lr * m_corrected["dW" + str(l)] / np.sqrt(v_corrected["dW" + str(l)] + epsilon)
            parameters["b" + str(l)] = parameters["b" + str(l)] - lr * m_corrected["db" + str(l)] / np.sqrt(v_corrected["db" + str(l)] + epsilon)
        return parameters, m, v
 
    def update_parameters(self, parameters, grads, learning_rate, cache, beta=0.9, epsilon=1e-8, nesterov_enable=False):
        if self.optimization == 'sgd':
            return self.update_parameters_sgd(parameters, grads, learning_rate), cache
        elif self.optimization == 'momentum':
            if nesterov_enable:
                return self.update_parameters_sgd_with_nesterov_momentum(parameters, grads, learning_rate, cache, beta)
            else:
                return self.update_parameters_sgd_with_momentum(parameters, grads, learning_rate, cache, beta)
        elif self.optimization == 'adagrad':
            return self.update_parameters_adagrad(parameters, grads, learning_rate, cache, epsilon)
        elif self.optimization == 'rmsprop':
            return self.update_parameters_rmsprop(parameters, grads, learning_rate, cache, beta, epsilon)
        
    def create_mini_batches(self, X, Y, batch_size=64):
        np.random.seed()
        m = X.shape[1]
        permutation = np.random.permutation(m)
        X_shuffled = X[:, permutation]
        Y_shuffled = Y[:, permutation]
        mini_batches = []
        num_complete_batches = m // batch_size
        for i in range(num_complete_batches):
            X_batch = X_shuffled[:, i*batch_size:(i+1)*batch_size]
            Y_batch = Y_shuffled[:, i*batch_size:(i+1)*batch_size]
            mini_batches.append((X_batch, Y_batch))
        if m % batch_size != 0:
            X_batch = X_shuffled[:, num_complete_batches*batch_size:]
            Y_batch = Y_shuffled[:, num_complete_batches*batch_size:]
            mini_batches.append((X_batch, Y_batch))
        return mini_batches
    
    def predict(self, X, y, parameters):
        m = X.shape[1]
        forward_cache, AL = self.forward_propagation(X, parameters, self.activation)
        if y.shape[0] == 1:
            y_pred = np.array(AL > 0.5, dtype=float)
        else:
            y= np.argmax(y, 0)
            y_pred = np.argmax(AL, 0)
        return np.round(np.sum((y_pred == y)/m), 2)
    
    def train(self, X_train, y_train, X_test, y_test, batch_size=None, seed=42, num_epoches=1000, threshold=0.01):
        parameters = self.initialize_parameters(self.layer_dims, seed)
        for param in parameters:
            print("{}: {}".format(param, parameters[param].shape))
        L = len(parameters) // 2
        velocity_cache = self.initialize_cache(parameters)
        m, v = self.initialize_adam(parameters)
        for epoch in range(1, num_epoches + 1):
            if batch_size is None:
                mini_batches = [(X_train, y_train)]
            else:
                mini_batches = self.create_mini_batches(X_train, y_train, batch_size)
            for X, Y in mini_batches:
                forward_cache, AL = self.forward_propagation(X, parameters, self.activation)
                cost = self.compute_cost(AL, Y)
                if (cost < threshold):
                    break
                grads = self.backpropagation(AL, Y, parameters, forward_cache, self.activation)
                if self.optimization == 'adam':
                    parameters, m, v = self.update_parameters_adam(parameters, grads, self.learning_rate, m=m, v=v, t=epoch, beta1=self.beta, beta2=self.beta2, epsilon=self.epsilon)
                else:
                    parameters, velocity_cache = self.update_parameters(parameters, grads, self.learning_rate, velocity_cache, self.beta, self.epsilon, self.nesterov_enable)
            train_precision = self.predict(X_train, y_train, parameters)
            test_precision = self.predict(X_test, y_test, parameters)
            if (epoch % 10 == 0):
                print("iter {}:\tcost: {}\ttrain_acc: {}\ttest_acc:{}".format(epoch, cost, train_precision, test_precision))
                print("="*70)
        return parameters
    
X_train = np.loadtxt('dataset/cat_train_x.csv', delimiter = ',')/255.0
Y_train = np.loadtxt('dataset/cat_train_y.csv', delimiter = ',').reshape(1, X_train.shape[1])
X_test = np.loadtxt('dataset/cat_test_x.csv', delimiter = ',')/255.0
Y_test = np.loadtxt('dataset/cat_test_y.csv', delimiter = ',').reshape(1, X_test.shape[1])

print(X_train.shape)
print(Y_train.shape)
print(X_test.shape)
print(Y_test.shape)

activation = 'sigmoid'
model = NeuronNetwork(layer_dims=[X_train.shape[0], 50, 24, 8, Y_train.shape[0]], activation=activation, learning_rate=0.1, beta=0.8, optimization='momentum', nesterov_enable=True)
parameters = model.train(X_train, Y_train, X_test, Y_test, num_epoches=10000, seed=90, threshold=0.002)
print(model.predict(X_test, Y_test, parameters))

# activation = 'relu'
# model = NeuronNetwork(layer_dims=[X_train.shape[0], 40, 28, 16, Y_train.shape[0]], activation=activation, learning_rate=0.05, optimization='sgd')
# parameters = model.train(X_train, Y_train, X_test, Y_test, num_iterations=10000, seed=63, threshold=0.002)
# print(model.predict(X_test, Y_test, parameters))