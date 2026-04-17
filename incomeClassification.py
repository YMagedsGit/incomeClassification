import numpy as  np
import pandas as pd
import torch
import torch.nn as nn
import torch.functional as F
from torch.utils.data import DataLoader,TensorDataset
from torch.utils.data import random_split
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torchmetrics import Accuracy,Recall,Precision
import kagglehub

# Download latest version
path = kagglehub.dataset_download("wenruliu/adult-income-dataset")

income = pd.read_csv(path+'/adult.csv')

#print(income.info())
#print(income.describe())

income = income.replace('?','other')
numerical_columns=['age', 'fnlwgt', 'educational-num', 'capital-gain', 'capital-loss','hours-per-week']
categorical_columns=['workclass','education','marital-status','occupation','relationship','race','gender','native-country']

income_map = {'<=50K': 0, '>50K': 1}
income['income'] = income['income'].map(income_map)

X = income[income.columns.drop('income')]
y = income['income']
X_train,X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True,stratify=income['income'])

from sklearn.preprocessing import LabelEncoder

labelEnc = LabelEncoder()
for column in categorical_columns:
  col = X_train[column]
  X_train[column] = labelEnc.fit_transform(col)
  col = X_test[column]
  X_test[column] = labelEnc.transform(col)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
X_test[numerical_columns] = scaler.transform(X_test[numerical_columns])

def handelingTheData(X,categorical_columns,numerical_columns):
  X_cat = torch.tensor(X[categorical_columns].values,dtype=torch.long)
  X_num = torch.tensor(X[numerical_columns].values,dtype=torch.long)
  return X_cat,X_num 


class AdultIncomeModel(nn.Module):
    def __init__(self, embedding_sizes, n_num):
        super().__init__()
        
        # 1. Define Embedding layers for each categorical column
        # embedding_sizes is a list of (num_categories, embedding_dim)
        self.embeddings = nn.ModuleList([
            nn.Embedding(ni, nf) for ni, nf in embedding_sizes
        ])
        
        # Calculate total dimensions after concatenation
        n_emb = sum(nf for ni, nf in embedding_sizes)
        self.total_input_dim = n_emb + n_num
        
        # 2. Main Feed-Forward Block
        self.layers = nn.Sequential(
            nn.Linear(self.total_input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            
            nn.Linear(32, 1) # Output 1 for binary classification (<=50k vs >50k)
        )
        
    def forward(self, x_cat, x_num):
        # Pass categorical data through their respective embeddings
        embeddings = [e(x_cat[:, i]) for i, e in enumerate(self.embeddings)]
        x = torch.cat(embeddings, 1)
        
        # Concatenate with numerical data
        x = torch.cat([x, x_num], 1)
        
        # Pass through the MLP
        return self.layers(x)

X_cat_train , X_num_train = handelingTheData(X_train,categorical_columns,numerical_columns)
X_cat_test, X_num_test = handelingTheData(X_test,categorical_columns,numerical_columns)
y_train_T = torch.tensor(y_train.values,dtype=torch.float).reshape(-1,1)
y_test_T = torch.tensor(y_test.values,dtype=torch.float).reshape(-1,1)


# Create a list of (unique_values, embedding_dimension)
embedding_sizes = []
for col in categorical_columns:
    num_unique = X_train[col].nunique()
    # Rule of thumb: dim is half the number of categories, capped at 50
    embed_dim = min(50, (num_unique + 1) // 2)
    embedding_sizes.append((num_unique, embed_dim))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize model
model = AdultIncomeModel(embedding_sizes, n_num=len(numerical_columns)).to(device)

pos_weight = torch.tensor(len(y_train[y_train==0])/len(y_train[y_train==1]))
pos_weight = torch.tensor(pos_weight-1)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

train_size = int(len(X_train)*0.8)
val_size = int(len(X_train)-train_size)
train_size

trainset = TensorDataset(X_cat_train,X_num_train,y_train_T)
testset= TensorDataset(X_cat_test,X_num_test,y_test_T)
train_subset, val_subset = random_split(
    trainset, 
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
train_loader = torch.utils.data.DataLoader(train_subset, batch_size=64, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_subset, batch_size=64, shuffle=False)
test_loader = DataLoader(testset,batch_size=64,shuffle=False)

def model_train_once(model,criterion,optimizer,train_loader):
  """
  A function to train a model once so we can make sure 
  to early stop
  Parameters:
    model -> the model to train
    criterion -> the criterion used
    optimizer -> optimizer used
    train_loader -> the data loader of the training dataset
  Returns 
    the loss of the model in that epoch
  """
  model.train()
  running_loss = 0.0
  for batch_cat, batch_num, batch_y in train_loader:
    # Move everything to the GPU/CPU
    batch_cat = batch_cat.to(device)
    batch_num = batch_num.to(device)
    batch_y = batch_y.to(device)
    optimizer.zero_grad()

    outputs = model(batch_cat, batch_num)
    
    loss = criterion(outputs,batch_y)

    loss.backward()

    optimizer.step()

    running_loss += loss.item()

  return running_loss

def validate(model,val_loader,criterion):
  """
  Validate the model once and check its loss
  Parameters:
    model -> the model to train
    criterion -> the criterion used
    val_loader -> the data loader of the validation dataset
  Returns 
    the loss of the model in that epoch
  
  """
  
  model.eval() # Set model to evaluation mode (fixes Batchnorm/Dropout)
  val_loss = 0.0
  with torch.no_grad(): # Disable gradient calculation to save memory/time
      for batch_cat, batch_num, batch_y in val_loader:
        batch_cat = batch_cat.to(device)
        batch_num = batch_num.to(device)
        batch_y = batch_y.to(device)          
        outputs = model(batch_cat,batch_num)
        loss = criterion(outputs, batch_y)
        val_loss += loss.item()
      return val_loss


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        """
        patience: How many epochs to wait after last time validation loss improved.
        min_delta: Minimum change in the monitored quantity to qualify as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_model_with_early_stopping(model, criterion, optimizer, train_loader, val_loader, 
                                   patience=3, min_delta=0.01, epochs=100, save_path='best_model.pth'):
    train_losses = []
    valid_losses = []
    best_val_loss = float('inf')
    
    early_stopper = EarlyStopping(patience=patience, min_delta=min_delta)

    for epoch in range(epochs):
        # 1. Train Phase
        raw_train_loss = model_train_once(model, criterion, optimizer, train_loader)
        avg_train_loss = raw_train_loss / len(train_loader)
        
        # 2. Validation Phase
        raw_val_loss = validate(model, val_loader, criterion)
        avg_val_loss = raw_val_loss / len(val_loader)

        # Record metrics
        train_losses.append(avg_train_loss)
        valid_losses.append(avg_val_loss)

        # 3. Save Best Model Logic
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Epoch {epoch+1}: New best validation loss ({avg_val_loss:.4f})! Model saved.")

        # 4. Early Stopping Check
        early_stopper(avg_val_loss)
        if early_stopper.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}.")
            break
            
    # Load the best weights back into the model before returning
    model.load_state_dict(torch.load(save_path))
    
    return train_losses, valid_losses

history = train_model_with_early_stopping(model,criterion,optimizer,train_loader,val_loader,save_path='model.pth')

accuracy_metric = Accuracy(task="binary").to(device)
precision_metric = Precision(task="binary", average=None).to(device)
recall_metric = Recall(task="binary", average=None).to(device)
model.eval() # Set model to evaluation mode
predictions = []
true_labels = []
with torch.no_grad(): # Disable gradient calculation to save memory/time
    for batch_cat, batch_num, batch_y in test_loader:
      batch_cat = batch_cat.to(device)
      batch_num = batch_num.to(device)
      batch_y = batch_y.to(device)          
      outputs = model(batch_cat,batch_num)
      loss = criterion(outputs, batch_y)
      # If logit > 0, the probability is > 50%.
      preds = (torch.sigmoid(outputs) > 0.5).int()
      predictions.append(preds)
      true_labels.append(batch_y)

predictions = torch.cat(predictions)
true_labels = torch.cat(true_labels)

  # Calculate Accuracy (Scalar)
accuracy = accuracy_metric(predictions, true_labels).item()

  # Calculate Precision and Recall per class and convert to lists
precision = precision_metric(predictions, true_labels).item()
recall = recall_metric(predictions, true_labels).item()
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Precision:{precision}, Recall: {recall}")
  


