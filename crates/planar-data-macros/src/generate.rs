//! The code the derives generate.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Error, Fields, FieldsNamed, Ident, Result, Type};

/// What `#[derive(Planar)]` was asked for.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Options {
    /// Derive `Serialize` and `Deserialize` on the planar struct, leaving its bookkeeping out of the serialized form. They are serde's, reached through
    /// `::planar_data::__serde`, so the user's crate needs no serde dependency of its own; `planar-data`'s `serde` feature must be on.
    pub serde: bool,
    /// Generate `par_iter()`: a parallel iterator over the packed elements, through `::planar_data::__rayon`, so `planar-data`'s `rayon` feature
    /// must be on. The packed element must be `Send` and the planar struct `Sync`.
    pub rayon: bool,
}

/// How the user's crate names `planar-data`'s items.
fn planar_data() -> TokenStream {
    quote!(::planar_data)
}

/// The fields of a struct with named fields.
fn named_fields(input: &DeriveInput) -> Result<&FieldsNamed> {
    match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => Ok(fields),
            _ => Err(Error::new_spanned(input, "a planar struct needs named fields")),
        },
        _ => Err(Error::new_spanned(input, "only a struct can be made planar")),
    }
}

/// The names and types of the fields, in order.
fn names_and_types(fields: &FieldsNamed) -> Result<(Vec<&Ident>, Vec<&Type>)> {
    let mut names = Vec::new();
    let mut types = Vec::new();
    for field in &fields.named {
        names.push(field.ident.as_ref().ok_or_else(|| Error::new_spanned(field, "a planar struct needs named fields"))?);
        types.push(&field.ty);
    }
    Ok((names, types))
}

/// `#[derive(Packed)]`: the packed element's sizes.
pub(crate) fn packed(input: &DeriveInput) -> Result<TokenStream> {
    let k = planar_data();
    let name = &input.ident;
    let (_, types) = names_and_types(named_fields(input)?)?;
    Ok(quote! {
        impl #k::traits::Packed for #name {
            fn min_binding_sizes() -> &'static [usize] {
                &[#(::core::mem::size_of::<#types>()),*]
            }
        }
    })
}

/// `#[derive(Planar)]`: the planar struct, its writers, its resizer, its builder, and the `Planar` impl.
pub(crate) fn planar(input: &DeriveInput, options: Options) -> Result<TokenStream> {
    let k = planar_data();
    let name = &input.ident;
    if !input.generics.params.is_empty() {
        return Err(Error::new_spanned(&input.generics, "a planar struct cannot be generic"));
    }
    let planar_name = format_ident!("Planar{}", name);
    let resizer_name = format_ident!("{}Resizer", planar_name);
    let builder_name = format_ident!("{}Builder", planar_name);
    let (names, types) = names_and_types(named_fields(input)?)?;
    // what is generated is as visible as what it is generated from: the types as the packed struct, each plane and its writer as its field
    let vis = &input.vis;
    let field_vis: Vec<_> = named_fields(input)?.named.iter().map(|field| &field.vis).collect();
    // `from_planes` takes every field, so it is as visible as the fields when they agree, and private to the module when they do not
    let planes_vis = match field_vis.first() {
        Some(first) if field_vis.iter().all(|other| quote!(#other).to_string() == quote!(#first).to_string()) => quote!(#first),
        Some(_) => quote!(),
        None => quote!(#vis),
    };
    let name_strings: Vec<String> = names.iter().map(|n| n.to_string()).collect();
    let indices: Vec<usize> = (0..names.len()).collect();
    let plane_count = names.len();

    let mut derives = vec![quote!(Clone), quote!(Debug), quote!(Default), quote!(PartialEq)];
    if options.serde {
        derives.push(quote!(#k::__serde::Serialize));
    }
    // serde's derive refers to `serde` by name unless told where it is: it is told it is planar-data's re-export
    let serde_crate = options.serde.then(|| {
        let path = format!("{} :: __serde", k);
        quote!(#[serde(crate = #path)])
    });
    let serde_skip = options.serde.then(|| quote!(#[serde(skip)]));
    // not derived: the planes of what is read must be checked to be one length, so they are read as `Vec`s and given to `from_planes`
    let deserialize = options.serde.then(|| {
        let path = format!("{} :: __serde", k);
        let planar_string = planar_name.to_string();
        quote! {
            impl<'de> #k::__serde::Deserialize<'de> for #planar_name {
                fn deserialize<D: #k::__serde::Deserializer<'de>>(deserializer: D) -> ::core::result::Result<Self, D::Error> {
                    #[derive(#k::__serde::Deserialize)]
                    #[serde(crate = #path, rename = #planar_string)]
                    struct Planes {
                        #(#names: ::std::vec::Vec<#types>,)*
                    }
                    let Planes { #(#names),* } = <Planes as #k::__serde::Deserialize<'de>>::deserialize(deserializer)?;
                    #planar_name::from_planes(#(#names),*).map_err(<D::Error as #k::__serde::de::Error>::custom)
                }
            }
        }
    });
    let plane_docs: Vec<String> = names.iter().map(|field| format!("The `{field}` plane: one element for each element of the packed struct.")).collect();

    let writers = names.iter().zip(&types).zip(&field_vis).map(|((field, ty), field_vis)| {
        let writer = format_ident!("{}_mut", field);
        let doc = format!(
            "The `{field}` elements in `elements`, to write to, or `None` if the range is not inside the plane. The range is marked dirty as \
             written, so that only it is sent on: this is the way to write the plane, and it marks dirty without being asked to. Copies the plane \
             first if another struct shares it (see `SharedPlane`)."
        );
        quote! {
            #[doc = #doc]
            #field_vis fn #writer(&mut self, elements: ::core::ops::Range<usize>) -> ::core::option::Option<&mut [#ty]> {
                self.#field.write(elements)
            }
        }
    });

    // the length of the planes, which are all one length: the first's, or none
    let len = match names.first() {
        Some(first) => quote! { self.asset.#first.len() },
        None => quote! { 0usize },
    };

    // `from_planes` checks that the planes are as long as each other, if there are any
    let from_planes = if names.is_empty() {
        quote! {
            /// A planar struct with no planes.
            #planes_vis fn from_planes() -> ::core::result::Result<Self, #k::LengthMismatch> {
                ::core::result::Result::Ok(<Self as ::core::default::Default>::default())
            }
        }
    } else {
        let first = names[0];
        let checks = names.iter().map(|plane| {
            let plane_name = plane.to_string();
            quote! {
                if #plane.len() != __len {
                    return ::core::result::Result::Err(#k::LengthMismatch::new(#plane_name, __len, #plane.len()));
                }
            }
        });
        quote! {
            /// A planar struct from its planes, or the first plane that is not as long as the first one.
            #planes_vis fn from_planes(#(#names: ::std::vec::Vec<#types>),*) -> ::core::result::Result<Self, #k::LengthMismatch> {
                let __len = #first.len();
                #(#checks)*
                ::core::result::Result::Ok(Self {
                    #(#names: #names.into(),)*
                    __usage: <#k::usage::PlanarUsage as ::core::default::Default>::default(),
                })
            }
        }
    };

    let len_body = match names.first() {
        Some(first) => quote!(self.#first.len()),
        None => quote!(0),
    };
    let builder_len_body = match names.first() {
        Some(first) => quote!(self.#first.len()),
        None => quote!(0),
    };

    // One pass over the packed elements for each plane. A large asset gathers its planes at once, a scoped thread each; not in a browser, where a
    // thread cannot be started.
    let gather_on_threads = (names.len() > 1).then(|| {
        let planes: Vec<_> = names.iter().map(|field| format_ident!("plane_{}", field)).collect();
        quote! {
            if !::core::cfg!(target_arch = "wasm32") && packed.len() >= PARALLEL_GATHER_FROM {
                let packed = packed.as_slice();
                return ::std::thread::scope(|scope| {
                    #(let #planes = scope.spawn(move || packed.iter().map(|x| x.#names.clone()).collect::<::std::vec::Vec<_>>());)*
                    Self {
                        #(#names: #planes.join().unwrap_or_else(|panic| ::std::panic::resume_unwind(panic)).into(),)*
                        __usage: <#k::usage::PlanarUsage as ::core::default::Default>::default(),
                    }
                });
            }
        }
    });
    let gather_on_threads = gather_on_threads.map(|body| {
        quote! {
            /// The number of elements from which the planes are gathered on threads.
            const PARALLEL_GATHER_FROM: usize = 1 << 16;
            #body
        }
    });

    let conversions = quote! {
            impl ::core::convert::From<::std::vec::Vec<#name>> for #planar_name {
                fn from(packed: ::std::vec::Vec<#name>) -> Self {
                    <Self as #k::traits::Planar>::from_packed(packed)
                }
            }

            impl ::core::iter::FromIterator<#name> for #planar_name {
                fn from_iter<I: ::core::iter::IntoIterator<Item = #name>>(elements: I) -> Self {
                    let mut builder = #builder_name::new();
                    builder.extend(elements);
                    builder.build()
                }
            }

            #[allow(dead_code, reason = "generated for the struct; not every program uses every part")]
            impl #planar_name {
                /// The packed elements, by value, gathered from the planes: one for each element, in order.
                #vis fn iter(&self) -> impl ::core::iter::ExactSizeIterator<Item = #name> + '_ {
                    (0..<Self as #k::traits::Planar>::len(self)).map(move |index| self.__gather(index))
                }

                /// The element at an index known to be inside every plane.
                fn __gather(&self, index: usize) -> #name {
                    #name { #(#names: self.#names[index].clone()),* }
                }
            }
    };

    let par_iter = options.rayon.then(|| {
        quote! {
            #[allow(dead_code, reason = "generated for the struct; not every program uses every part")]
            impl #planar_name {
                /// The packed elements, by value, gathered from the planes in parallel: one for each element, in order. The parallel form of `iter()`.
                #vis fn par_iter(&self) -> impl #k::__rayon::iter::IndexedParallelIterator<Item = #name> + '_ {
                    use #k::__rayon::iter::{IntoParallelIterator, ParallelIterator};
                    (0..<Self as #k::traits::Planar>::len(self)).into_par_iter().map(move |index| self.__gather(index))
                }
            }
        }
    });

    Ok(quote! {
        /// The planar form of the packed struct: one plane for each field.
        #[derive(#(#derives),*)]
        #serde_crate
        #vis struct #planar_name {
            #(
                #[doc = #plane_docs]
                #field_vis #names: #k::shared::SharedPlane<#types>,
            )*
            /// What the struct is for, and whether its planes have moved elsewhere. Not part of the serialized form.
            #serde_skip
            __usage: #k::usage::PlanarUsage,
        }

        #[allow(dead_code, reason = "generated for the struct; not every program uses every part")]
        impl #planar_name {
            /// This struct for being sent on only: the planes move to wherever they are sent, and this struct is left with none.
            #vis fn into_render_only(mut self) -> Self {
                if self.__usage == #k::usage::PlanarUsage::Editable {
                    self.__usage = #k::usage::PlanarUsage::RenderOnly;
                }
                self
            }

            /// What the struct is for, and whether its planes have moved elsewhere.
            #vis fn usage(&self) -> #k::usage::PlanarUsage {
                self.__usage
            }

            #from_planes

            /// A builder that appends elements, for building a struct that does not exist yet.
            #vis fn builder() -> #builder_name {
                #builder_name::new()
            }

            #(#writers)*
        }

        /// A change of the length of a planar struct. A set of dirty ranges cannot describe one, so it is recorded in the dirty set of the plane (shown by
        /// `PlanarDirty::resized`), and whoever sends the planes to a copy replaces the copy whole. There is no other way to change a plane's length.
        #[allow(dead_code, reason = "generated for the struct; not every program uses every part")]
        #vis struct #resizer_name<'a> {
            asset: &'a mut #planar_name,
        }

        #[allow(dead_code, reason = "generated for the struct; not every program uses every part")]
        impl<'a> #resizer_name<'a> {
            /// The resizer of the struct, or `None` if its planes have moved elsewhere (there is nothing to change).
            #vis fn new(asset: &'a mut #planar_name) -> ::core::option::Option<Self> {
                if matches!(asset.__usage, #k::usage::PlanarUsage::Moved { .. }) {
                    return ::core::option::Option::None;
                }
                ::core::option::Option::Some(Self { asset })
            }

            /// Appends one element to every plane.
            #vis fn push(&mut self, value: #name) {
                #(self.asset.#names.push(value.#names);)*
            }

            /// Cuts every plane to at most `len` elements.
            #vis fn truncate(&mut self, len: usize) {
                #(self.asset.#names.truncate(len);)*
            }

            /// Inserts an element at `index` in every plane. `false` (and nothing changed) if `index` is past the end.
            #[must_use = "false means the index was past the end and nothing was inserted"]
            #vis fn insert(&mut self, index: usize, value: #name) -> bool {
                if index > #len {
                    return false;
                }
                #(let _ = self.asset.#names.insert(index, value.#names);)*
                true
            }

            /// Removes the element at `index` from every plane and returns it, moving the rest down. `None` (and nothing changed) if `index` is past the end.
            #vis fn remove(&mut self, index: usize) -> ::core::option::Option<#name> {
                if index >= #len {
                    return ::core::option::Option::None;
                }
                ::core::option::Option::Some(#name { #(#names: self.asset.#names.remove(index)?,)* })
            }

            /// Removes the element at `index` from every plane and returns it, putting the last element in its place. `None` (and nothing changed) if `index` is past the end.
            #vis fn swap_remove(&mut self, index: usize) -> ::core::option::Option<#name> {
                if index >= #len {
                    return ::core::option::Option::None;
                }
                ::core::option::Option::Some(#name { #(#names: self.asset.#names.swap_remove(index)?,)* })
            }

            /// Removes every element.
            #vis fn clear(&mut self) {
                #(self.asset.#names.clear();)*
            }

            /// Makes room in every plane for `additional` more elements. Marks nothing: the length does not change.
            #vis fn reserve(&mut self, additional: usize) {
                #(self.asset.#names.reserve(additional);)*
            }
        }

        impl<'a> ::core::ops::Deref for #resizer_name<'a> {
            type Target = #planar_name;

            fn deref(&self) -> &#planar_name {
                self.asset
            }
        }

        impl<'a> ::core::ops::DerefMut for #resizer_name<'a> {
            fn deref_mut(&mut self) -> &mut #planar_name {
                self.asset
            }
        }

        /// Builds a planar struct by appending elements: the planes are filled as they are, with no packed copy of the elements first.
        #[derive(Clone, Debug, Default)]
        #[allow(dead_code, reason = "generated for the struct; not every program uses every part")]
        #vis struct #builder_name {
            #(#names: ::std::vec::Vec<#types>,)*
        }

        impl ::core::iter::Extend<#name> for #builder_name {
            fn extend<I: ::core::iter::IntoIterator<Item = #name>>(&mut self, elements: I) {
                let elements = elements.into_iter();
                self.reserve(elements.size_hint().0);
                for value in elements {
                    self.push(value);
                }
            }
        }

        impl ::core::iter::FromIterator<#name> for #builder_name {
            fn from_iter<I: ::core::iter::IntoIterator<Item = #name>>(elements: I) -> Self {
                let mut builder = Self::new();
                ::core::iter::Extend::extend(&mut builder, elements);
                builder
            }
        }

        impl<'a> ::core::iter::Extend<#name> for #resizer_name<'a> {
            fn extend<I: ::core::iter::IntoIterator<Item = #name>>(&mut self, elements: I) {
                let elements = elements.into_iter();
                self.reserve(elements.size_hint().0);
                for value in elements {
                    self.push(value);
                }
            }
        }

        #[allow(dead_code, reason = "generated for the struct; not every program uses every part")]
        impl #builder_name {
            /// A builder with no elements.
            #vis fn new() -> Self {
                <Self as ::core::default::Default>::default()
            }

            /// A builder with room for `capacity` elements in every plane.
            #vis fn with_capacity(capacity: usize) -> Self {
                Self { #(#names: ::std::vec::Vec::with_capacity(capacity),)* }
            }

            /// Room for `additional` more elements in every plane.
            #vis fn reserve(&mut self, additional: usize) {
                #(self.#names.reserve(additional);)*
            }

            /// Appends one element to every plane.
            #vis fn push(&mut self, value: #name) {
                #(self.#names.push(value.#names);)*
            }

            /// Cuts the planes to `len` elements, or appends copies of `value` until they have that many.
            #vis fn resize(&mut self, len: usize, value: #name) {
                #(self.#names.resize(len, value.#names.clone());)*
            }

            /// How many elements have been appended.
            #vis fn len(&self) -> usize {
                #builder_len_body
            }

            /// Whether no element has been appended.
            #vis fn is_empty(&self) -> bool {
                self.len() == 0
            }

            /// The planar struct of the elements appended.
            #vis fn build(self) -> #planar_name {
                #planar_name {
                    #(#names: self.#names.into(),)*
                    __usage: <#k::usage::PlanarUsage as ::core::default::Default>::default(),
                }
            }
        }

        impl #k::traits::RenderOnly for #planar_name {
            fn render_len(&self) -> usize {
                match self.__usage {
                    #k::usage::PlanarUsage::Moved { len } => len,
                    _ => <Self as #k::traits::Planar>::len(self),
                }
            }

            fn usage(&self) -> #k::usage::PlanarUsage {
                self.__usage
            }

            fn into_render_only(self) -> Self {
                // the struct's own method of the same name (an inherent method is chosen before a trait's)
                #planar_name::into_render_only(self)
            }

            fn take_planes(&mut self) -> ::core::option::Option<Self> {
                if matches!(self.__usage, #k::usage::PlanarUsage::Moved { .. }) {
                    return ::core::option::Option::None;
                }
                let moved = #k::usage::PlanarUsage::Moved { len: <Self as #k::traits::Planar>::len(self) };
                self.__usage = moved;
                ::core::option::Option::Some(Self {
                    #(#names: ::core::mem::take(&mut self.#names),)*
                    __usage: moved,
                })
            }
        }

        impl #k::traits::Planar for #planar_name {
            type PackedType = #name;

            fn get(&self, index: usize) -> ::core::option::Option<#name> {
                if index >= <Self as #k::traits::Planar>::len(self) {
                    return ::core::option::Option::None;
                }
                ::core::option::Option::Some(#name { #(#names: self.#names.get(index)?.clone()),* })
            }

            fn len(&self) -> usize {
                #len_body
            }

            fn plane_count() -> usize {
                #plane_count
            }

            fn stable_type_path() -> &'static str {
                ::core::concat!(::core::module_path!(), "::", ::core::stringify!(#planar_name))
            }

            fn plane_names() -> &'static [&'static str] {
                &[#(#name_strings),*]
            }

            fn plane_bytes(&self, plane: usize, elements: ::core::ops::Range<usize>) -> ::core::option::Option<(u64, ::std::borrow::Cow<'_, [u8]>)> {
                match plane {
                    #(#indices => #k::dirty::plane_range(self.#names.as_slice(), elements),)*
                    _ => ::core::option::Option::None,
                }
            }

            fn plane_dirty(&self, plane: usize) -> ::core::option::Option<&#k::dirty::PlaneDirty> {
                match plane {
                    #(#indices => ::core::option::Option::Some(self.#names.dirty()),)*
                    _ => ::core::option::Option::None,
                }
            }

            fn is_dirty(&self) -> bool {
                false #(|| !self.#names.dirty().is_empty())*
            }

            fn take_dirty(&mut self) -> #k::dirty::PlanarDirty {
                #k::dirty::PlanarDirty::from_planes([#(self.#names.take_dirty()),*])
            }

            fn set(&mut self, index: usize, value: #name) -> bool {
                if index >= <Self as #k::traits::Planar>::len(self) {
                    return false;
                }
                #(
                    if let ::core::option::Option::Some(slot) =
                        self.#names.write(index..index + 1).and_then(|plane| plane.first_mut())
                    {
                        *slot = value.#names;
                    }
                )*
                true
            }

            fn to_packed(&self) -> ::std::vec::Vec<#name> {
                (0..<Self as #k::traits::Planar>::len(self)).map(|index| self.__gather(index)).collect()
            }

            fn from_packed(packed: ::std::vec::Vec<#name>) -> Self {
                #gather_on_threads
                Self {
                    #(#names: packed.iter().map(|x| x.#names.clone()).collect(),)*
                    __usage: <#k::usage::PlanarUsage as ::core::default::Default>::default(),
                }
            }

            fn subset(&self, indices: &[usize]) -> ::core::result::Result<Self, #k::IndexOutOfBounds> {
                // the length every plane has
                let len = [#(self.#names.len()),*].into_iter().min().unwrap_or(0);
                if let ::core::option::Option::Some(&index) = indices.iter().find(|&&index| index >= len) {
                    return ::core::result::Result::Err(#k::IndexOutOfBounds::new(index, len));
                }
                ::core::result::Result::Ok(Self {
                    #(#names: indices.iter().map(|&index| self.#names[index].clone()).collect(),)*
                    __usage: <#k::usage::PlanarUsage as ::core::default::Default>::default(),
                })
            }
        }

        #conversions

        #deserialize

        #par_iter
    })
}
