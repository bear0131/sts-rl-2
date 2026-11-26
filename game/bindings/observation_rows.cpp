#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <cstring>

namespace {

bool matches_row(PyArrayObject *source, PyArrayObject *batch) {
    const int ndim = PyArray_NDIM(source);
    return PyArray_IS_C_CONTIGUOUS(source) && PyArray_ISNOTSWAPPED(source)
        && PyArray_TYPE(source) == PyArray_TYPE(batch)
        && PyArray_ITEMSIZE(source) == PyArray_ITEMSIZE(batch)
        && ndim + 1 == PyArray_NDIM(batch)
        && (ndim == 0 || std::memcmp(PyArray_DIMS(source), PyArray_DIMS(batch) + 1,
                                      ndim * sizeof(npy_intp)) == 0);
}

// The rollout buffer owns its destination arrays. On fallback the caller
// overwrites every field, including any rows already copied by this call.
PyObject *copy_rows(PyObject *, PyObject *args) {
    PyObject *rows, *fields;
    if (!PyArg_ParseTuple(args, "OO", &rows, &fields)) return nullptr;
    if (!PyList_CheckExact(rows) || !PyDict_CheckExact(fields)) Py_RETURN_FALSE;

    const Py_ssize_t count = PyList_GET_SIZE(rows);
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(fields, &pos, &key, &value)) {
        if (!PyArray_CheckExact(value)) Py_RETURN_FALSE;
        auto *batch = reinterpret_cast<PyArrayObject *>(value);
        if (PyArray_NDIM(batch) < 1 || PyArray_DIM(batch, 0) != count
            || !PyArray_ISCARRAY(batch) || !PyArray_ISNOTSWAPPED(batch)
            || !(PyArray_ISBOOL(batch) || PyArray_ISINTEGER(batch) || PyArray_ISFLOAT(batch))) {
            Py_RETURN_FALSE;
        }
        for (Py_ssize_t i = 0; i < count; ++i) {
            PyObject *row = PyList_GET_ITEM(rows, i);
            if (!PyDict_CheckExact(row)) Py_RETURN_FALSE;
            PyObject *item = PyDict_GetItemWithError(row, key);
            if (!item && PyErr_Occurred()) return nullptr;
            if (!item || !PyArray_CheckExact(item)) Py_RETURN_FALSE;
            auto *source = reinterpret_cast<PyArrayObject *>(item);
            if (!matches_row(source, batch)) Py_RETURN_FALSE;
            if (PyArray_NBYTES(source)) {
                std::memmove(PyArray_GETPTR1(batch, i), PyArray_DATA(source), PyArray_NBYTES(source));
            }
        }
    }
    Py_RETURN_TRUE;
}

PyMethodDef methods[] = {
    {"copy_rows", copy_rows, METH_VARARGS, "Copy observation rows into allocated rollout fields."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "sts_obs_pack", nullptr, -1, methods};

}  // namespace

PyMODINIT_FUNC PyInit_sts_obs_pack() {
    import_array();
    return PyModule_Create(&module);
}
