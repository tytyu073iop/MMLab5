import matplotlib.pyplot as plt

def generate_graph(name: str, arr: list):
    plt.clf()
    plt.title = name
    plt.xlabel('num of element in the array')
    plt.ylabel('value')
    plt.plot(arr, marker='o')
    plt.savefig(f'{name}.png')

if __name__ == '__main__':
    generate_graph('test', [1,2,3,4,5])