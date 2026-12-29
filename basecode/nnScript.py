import numpy as np
from scipy.optimize import minimize
from scipy.io import loadmat
from math import sqrt
import time
import pickle
from pathlib import Path


def initializeWeights(n_in, n_out):
    
    epsilon = sqrt(6) / sqrt(n_in + n_out + 1)
    W = (np.random.rand(n_out, n_in + 1) * 2 * epsilon) - epsilon
    return W

def sigmoid(z):
    
    return (1.0 / (1.0 + np.exp(-z)))
    
def rearrange_data(temp_data, temp_label):
    
    size = range(temp_data.shape[0])
    perm = np.random.permutation(size)
    data = temp_data[perm]
    data = data / 255.0
    label = temp_label[perm]
    return data, label
    
def forward_pass(training_data_i, W1, W2):
    
    net_ip = np.dot(training_data_i, W1.T)
    
    hidden_op = sigmoid(net_ip)
    
    hidden_op_i = np.concatenate((np.ones((hidden_op.shape[0],1)), hidden_op), axis=1)
    
    net_op = np.dot(hidden_op_i, W2.T)
    
    output = sigmoid(net_op)
    
    return hidden_op_i, output


def split_digits(mat, validation_size=1000, seed=42):
    """Return shuffled, scaled splits with a training-only feature mask."""
    if type(validation_size) is not int or validation_size < 1:
        raise ValueError("validation_size must be a positive integer per digit")
    rng = np.random.default_rng(seed)
    train, valid, test = [], [], []
    width = None
    for digit in range(10):
        blocks = []
        for key in (f"train{digit}", f"test{digit}"):
            pixels = np.asarray(mat.get(key))
            if (pixels.ndim != 2 or not pixels.size or pixels.dtype.kind not in "iuf"
                    or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255):
                raise ValueError(f"{key}: expected nonempty numeric pixels in [0, 255]")
            if width is None:
                width = pixels.shape[1]
            if pixels.shape[1] != width:
                raise ValueError(f"{key}: inconsistent image width")
            blocks.append(pixels)
        rows, held_out = blocks
        if len(rows) <= validation_size:
            raise ValueError(f"train{digit}: no rows left for training")
        order = rng.permutation(len(rows))
        valid.append(rows[order[:validation_size]])
        train.append(rows[order[validation_size:]])
        test.append(held_out)

    def pack(parts):
        labels = np.repeat(np.arange(10), list(map(len, parts)))
        order = rng.permutation(len(labels))
        return np.concatenate(parts)[order], labels[order]

    x, y = pack(train)
    keep = np.flatnonzero(x.max(axis=0) != x.min(axis=0))
    if not keep.size:
        raise ValueError("All training pixels are constant")
    v, vy = pack(valid)
    t, ty = pack(test)
    return x[:, keep]/255., y, v[:, keep]/255., vy, t[:, keep]/255., ty, keep.tolist()


def preprocess(path=None, seed=42):
    path = Path(path) if path is not None else Path(__file__).with_name("mnist_all.mat")
    return split_digits(loadmat(str(path)), seed=seed)


def baseline(labels, targets):
    majority = np.bincount(labels).argmax()
    return np.mean(targets == majority)


def demo():
    data = {}
    for digit in range(10):
        data[f"train{digit}"] = np.array([[digit, 0, i] for i in range(4)])
        data[f"test{digit}"] = np.array([[digit, 255, 0]])
    x, y, v, vy, t, ty, features = split_digits(data, 1)
    print(f"rows {len(x)}/{len(v)}/{len(t)} | pixels {features}")
    print(f"Validation majority baseline {baseline(y, vy):.1%}")


def nnObjFunction(params, *args):
    
    n_input, n_hidden, n_class, training_data, training_label, lambdaval = args

    w1 = params[0:n_hidden * (n_input + 1)].reshape((n_hidden, (n_input + 1)))
    w2 = params[(n_hidden * (n_input + 1)):].reshape((n_class, (n_hidden + 1)))
    
    obj_val = 0
    n_count = training_data.shape[0]
    
    training_data_i = np.concatenate((np.ones((training_data.shape[0],1)), training_data), axis=1)
    
    hidden_op_i,output_data = forward_pass(training_data_i, w1, w2)
    
    label_output = np.zeros((n_count, n_class), dtype=int)
        
        
    size = np.size(training_label)
    label_output = np.zeros((size, n_class), dtype=int)
    for i in range(n_count):
        index = int(training_label[i])
        label_output[i][index] = 1
        
    label_output.T

    term1 = np.log(1-output_data)
    term2 = 1-label_output
    
    sum_term = np.sum(np.multiply(label_output,np.log(output_data)) + np.multiply(term2,term1))
    error = sum_term/(-n_count)
    
    delta = output_data- label_output
    w2_gradient = np.dot(delta.T, hidden_op_i)
   
    term11 = np.dot(delta,w2) * (hidden_op_i * (1.0-hidden_op_i))
    
    w1_gradient = np.dot( term11.T, training_data_i)
    w1_gradient = w1_gradient[1:, :]
    
    regularization =  lambdaval * (np.sum(w1**2) + np.sum(w2**2)) / (2*n_count)
    obj_val = error + regularization
    
    w1_gradient_reg = (w1_gradient + lambdaval * w1)/n_count
    w2_gradient_reg = (w2_gradient + lambdaval * w2)/n_count

    obj_grad = np.concatenate((w1_gradient_reg.flatten(), w2_gradient_reg.flatten()), 0)

    return (obj_val, obj_grad)


def nnPredict(w1, w2, training_data):

    training_data_i = np.concatenate((np.ones((training_data.shape[0],1)), training_data), axis=1)
    
    hidden_op_i,output_data = forward_pass(training_data_i, w1, w2)

    labels = labels = np.argmax(output_data, axis=1)

    return labels



def train():
    np.random.seed(42)
    train_data, train_label, validation_data, validation_label, test_data, test_label, featureIndices = preprocess()

    print(f"Validation majority baseline {baseline(train_label, validation_label):.1%}")
    print('Total Indices: '+str(len(featureIndices)))


    n_input = train_data.shape[1]

    # set the number of nodes in hidden unit (not including bias unit)
    n_hidden = 20

    # set the number of nodes in output unit
    n_class = 10

    # initialize the weights into some random matrices
    initial_w1 = initializeWeights(n_input, n_hidden)
    initial_w2 = initializeWeights(n_hidden, n_class)

    # unroll 2 weight matrices into single column vector
    initialWeights = np.concatenate((initial_w1.flatten(), initial_w2.flatten()), 0)

    # set the regularization hyper-parameter
    lambdaval = 10

    args = (n_input, n_hidden, n_class, train_data, train_label, lambdaval)

    # Train Neural Network using fmin_cg or minimize from scipy,optimize module. Check documentation for a working example

    opts = {'maxiter': 50}  # Preferred value.

    nn_params = minimize(nnObjFunction, initialWeights, jac=True, args=args, method='CG', options=opts)

    # In Case you want to use fmin_cg, you may have to split the nnObjectFunction to two functions nnObjFunctionVal
    # and nnObjGradient. Check documentation for this function before you proceed.
    # nn_params, cost = fmin_cg(nnObjFunctionVal, initialWeights, nnObjGradient,args = args, maxiter = 50)


    # Reshape nnParams from 1D vector into w1 and w2 matrices
    w1 = nn_params.x[0:n_hidden * (n_input + 1)].reshape((n_hidden, (n_input + 1)))
    w2 = nn_params.x[(n_hidden * (n_input + 1)):].reshape((n_class, (n_hidden + 1)))

    # Test the computed parameters

    predicted_label = nnPredict(w1, w2, train_data)

    # find the accuracy on Training Dataset

    print('Training set Accuracy:' + str(100 * np.mean((predicted_label == train_label).astype(float))) + '%')

    predicted_label = nnPredict(w1, w2, validation_data)

    # find the accuracy on Validation Dataset

    print('Validation set Accuracy:' + str(100 * np.mean((predicted_label == validation_label).astype(float))) + '%')

    predicted_label = nnPredict(w1, w2, test_data)

    # find the accuracy on Validation Dataset

    print('Test set Accuracy:' + str(100 * np.mean((predicted_label == test_label).astype(float))) + '%')


    details = {
        
                "selected features": featureIndices,
                "n hidden": n_hidden,
                "w1": w1,
                "w2": w2,
                "lambda": lambdaval
                }

    pickle.dump( details, open( "params.pickle", "wb" ) )



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Digit classifier")
    parser.add_argument("--demo", action="store_true", help="check splits without training")
    options = parser.parse_args()
    if options.demo:
        demo()
    else:
        train()
