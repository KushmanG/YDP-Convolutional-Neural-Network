from a_imports import *

'''ez stuff
'''
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(i_configs.CONV1_IN, i_configs.CONV1_OUT, i_configs.KERNEL_SIZE, padding = i_configs.PADDING, padding_mode = "circular")
        self.batchnorm1 = nn.BatchNorm2d(i_configs.BATCHNORM_1)
        self.conv2 = nn.Conv2d(i_configs.CONV2_IN, i_configs.CONV2_OUT, i_configs.KERNEL_SIZE, padding = i_configs.PADDING, padding_mode = "circular")
        self.batchnorm2 = nn.BatchNorm2d(i_configs.BATCHNORM_2)
        self.conv3 = nn.Conv2d(i_configs.CONV3_IN, i_configs.CONV3_OUT, i_configs.KERNEL_SIZE, padding = i_configs.PADDING, padding_mode = "circular")
        self.batchnorm3 = nn.BatchNorm2d(i_configs.BATCHNORM_3)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(i_configs.POOLING_MATRIX_SIZE) # Pooling matrix size is 2x2
        self.GAP = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(i_configs.DROPOUT_RATE) # 30% samples dropped from a flat vector 
        self.lin1 = nn.Linear(i_configs.LIN1_IN, i_configs.LIN1_OUT)
        self.lin2 = nn.Linear(i_configs.LIN2_IN, i_configs.LIN2_OUT)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.batchnorm2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv3(x)
        x = self.batchnorm3(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.GAP(x)
        x = torch.flatten(x,1)
        x = self.dropout(x)
        x = self.lin1(x)
        x = self.relu(x) 
        x = self.lin2(x)
        
        return x

# Program Completed
'''
Model-1:
3 layers, each having the flow:
    Convolution --> Batch Normalization --> ReLU (Activation function) --> Pooling

    Followed by Global Average Pooling (GAP) then flattening for the classic NN
    Then a dropout layer
    Then the first linearization followed by ReLU and another linearization

    Parameters used in initial model:
        KERNEL_SIZE = 3
        PADDING = 1
        POOLING_MATRIX_SIZE = 2
        DROPOUT_RATE = 0.3
        CONV1_IN = 1
        CONV1_OUT = CONV2_IN = BATCHNORM_1 = 16
        CONV2_OUT = CONV3_IN = BATCHNORM_2 = 32
        CONV3_OUT = CONV4_IN = BATCHNORM_3 = 64

        LIN1_IN = 64
        LIN1_OUT = LIN2_IN = 64
        LIN2_OUT = LIN3_IN = 2
'''
