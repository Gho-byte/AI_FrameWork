#include <algorithm>
#include <functional>
#include <memory>
#include <ostream>
#include <stdfloat>
#include <iostream>
#include <cmath>
#include <string.h>
#include <vector>

using std::cout;
using std::vector;
using std::string;
using std::function;
using std::shared_ptr;
using std::make_shared;
using std::enable_shared_from_this;
using std::endl;

class  Value : public enable_shared_from_this<Value>{
    public:
        float data;
        float grad = 0;
        vector<shared_ptr<Value>> children;
        function<void()> _backward;

    //constructor
    Value(float _data, vector<const Value*> _children = {}): data(_data), children(_children) {}

    Value operator+(Value& other){

        auto out = std::make_shared<Value>(this->data + other.data, vector<shared_ptr<Value>>{&this, other});
        out->_backward = [this, &other, &out](){
            this->grad += out->grad;
            other.grad += out->grad;
        };
        return *out;
    }

    Value operator*(Value& other){
        auto out = new Value(data * other.data, {this, &other});
        out->_backward = [this, &other, &out](){
            this->grad += other.data * out->grad;
            other.grad += this->data * out->grad;
        };
        return *out;
    }
};

void build_topo(Value* node, vector<const Value*> *out_vector)
{
    for (const Value *vec_node : *out_vector)
        if (node == vec_node) return;
    
    for (const Value* child : node->children)
        build_topo(const_cast<Value*>(child), out_vector);

    out_vector->push_back(node);
}


int main()
{
    auto a = Value(-3.6);
    auto b = Value(5.3);
    auto c = a * b;
    auto e = Value(7);
    auto d = c + e;
    auto f = Value(-7);
    auto L = d * f;

    vector<const Value*> topo_vector;
    build_topo(&L, &topo_vector);
    L.grad = 1;

    for (int iter = topo_vector.size() - 1; iter >= 0; iter--)
        if (topo_vector[iter]->_backward)
            topo_vector[iter]->_backward();
    for (int i = 0; i < topo_vector.size(); i++)
        cout << "The grad of node " << i+1 << " is: " << topo_vector[i]->grad << endl;    
    
    return 0;
}