#include "iostream"

using std::cout;

int mul (int a, int b)
{
    return a * b;
}

int main()
{
    auto *funPtr = &(() {

    });
    cout << "The funPtr is: " << funPtr << std::endl;
    return 0;
}